"""Tests for iteration3.py and run_iteration3.py (synthetic data only)."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import iteration3 as X
import pipeline as P
import riskmap as RM
from make_synthetic import PLANTED_EMERGING

ROOT = Path(__file__).parent


@pytest.fixture(scope="module")
def cfg():
    return X.load_config(ROOT / "iteration3_config.json")


@pytest.fixture(scope="module")
def inp(cfg, tmp_path_factory):
    return X.load_inputs(cfg, "synthetic", workdir=tmp_path_factory.mktemp("inputs"))


@pytest.fixture(scope="module")
def main_run(inp, cfg):
    return X.run_validation(inp, cfg)


# --------------------------------------------------------------------------- config
def test_shipped_config_is_valid_and_not_confirmed(cfg):
    assert cfg["decisions_confirmed"] is False          # the team confirms, not the code
    assert cfg["hit_rule"] in ("top_quartile", "top_tercile", "above_city")


@pytest.mark.parametrize("bad", [{"hit_rule": "top_half"}, {"k": 0}, {"segments": ["Tourists"]},
                                 {"saturated": {"method": "list", "list": ["99"]}},
                                 {"saturated": {"method": "top_k_pressure_floor", "min_mean_visitors": None}},
                                 {"weights": {"pressure": -1}}, {"risk_cuts": [0.5, 0.25, 0.1]}])
def test_bad_decisions_are_refused_with_a_message(bad):
    with pytest.raises(ValueError, match="iteration3_config.json"):
        X.validate_config(X._merge(X.DEFAULTS, bad))


def test_lock_flags_decisions_changed_after_the_first_run(tmp_path, cfg):
    lock = tmp_path / "lock.json"
    assert not X.check_lock(lock, cfg)["changed_after_first_run"]
    assert not X.check_lock(lock, cfg)["changed_after_first_run"]          # same decisions: fine
    changed = X.validate_config(X._merge(cfg, {"hit_rule": "above_city"}))
    out = X.check_lock(lock, changed)
    assert out["changed_after_first_run"] and "Follow-up Register" in out["warning"]
    assert len(out["history"]) == 3


def test_team_weights_are_the_index_that_is_validated():
    v = X.variants_for({"pressure": 0.5, "growth": 1, "mix": 1, "spill": 1})
    first = next(iter(v))
    assert first == "ETI (team weights)" and v[first]["pressure"] == 0.5
    assert "ETI (equal weights)" in v                                     # still reported
    assert next(iter(X.variants_for({"pressure": 1, "growth": 1, "mix": 1, "spill": 1}))) == "ETI (equal weights)"


# --------------------------------------------------------------------------- saturated set
def test_saturated_list_and_floor(inp, cfg):
    ref = pd.date_range(*P.REF_MONTHS, freq="MS")
    fm = inp.flows(cfg["segments"])
    assert X.define_saturated({"method": "list", "list": ["01", "02"]}, inp.vp, fm, inp.pop, ref) == ["01", "02"]
    plain = X.define_saturated({"method": "top_k_pressure", "k": 10}, inp.vp, fm, inp.pop, ref)
    vis = inp.vp[inp.vp["month"].isin(ref)].groupby("barrio")["visitors"].mean()
    floor = float(vis.quantile(0.6))
    fl = X.define_saturated({"method": "top_k_pressure_floor", "k": 10, "min_mean_visitors": floor}, inp.vp, fm, inp.pop, ref)
    assert len(plain) == 10 and len(fl) == 10
    assert all(vis[c] >= floor for c in fl)


def test_saturated_set_never_reads_2025(inp, cfg):
    ref = pd.date_range(*P.REF_MONTHS, freq="MS")
    vp2 = inp.vp.copy()
    vp2.loc[vp2["month"] >= "2025-01-01", "visitor_pressure"] = 1e6
    vp2.loc[vp2["month"] >= "2025-01-01", "visitors"] = 1e9
    s = {"method": "top_k_pressure_floor", "k": 10, "min_mean_visitors": 1000}
    fm = inp.flows(cfg["segments"])
    assert X.define_saturated(s, inp.vp, fm, inp.pop, ref) == X.define_saturated(s, vp2, fm, inp.pop, ref)


# --------------------------------------------------------------------------- runs
def test_synthetic_story_is_recovered_through_the_real_file_layout(main_run, cfg):
    v = X.verdict(main_run, cfg["k"])
    assert v["index_beats_baseline"] and v["index_hits"] >= 7
    em = main_run["result"]["objectives"]["emerging_top"]
    assert len(set(em) & set(PLANTED_EMERGING)) >= 6


def test_weight_check_ignores_2025(inp, cfg):
    a = X.run_weight_check(inp, cfg)
    tv2 = inp.tv.copy()
    tv2.loc[tv2["month"] >= "2025-01-01", "visitors"] = tv2.loc[tv2["month"] >= "2025-01-01", "visitors"] * 7
    inp2 = X.Inputs(mode="synthetic", pop=inp.pop, names=inp.names, tv=tv2, tc=inp.tc, flows_for=inp.flows_for,
                    coverage=inp.coverage, geometry_path=None)
    b = X.run_weight_check(inp2, cfg)
    pd.testing.assert_frame_equal(a["result"]["table"], b["result"]["table"])


def test_missing_days_do_not_move_a_share_based_indicator(inp, cfg, main_run):
    r = X.i17_check(inp, cfg, main_run)
    assert r["run"] and r["months_with_missing_days"] == ["2024-02"]
    assert r["max_abs_change_spillover_z"] < 1e-9 and r["validation_unchanged"]


def test_adjust_for_missing_days_scales_only_short_months():
    f = pd.DataFrame({"month": pd.to_datetime(["2024-02-01", "2024-03-01"]), "origin": "01", "dest": "02", "trips": [28.0, 31.0]})
    cov = pd.DataFrame({"ym": ["2024-02", "2024-03"], "n_days": [28, 31], "days_in_month": [29, 31]})
    out = X.adjust_for_missing_days(f, cov)
    assert out["trips"].tolist() == pytest.approx([29.0, 31.0])


def test_sensitivity_reports_every_alternative_but_not_the_configured_one(inp, cfg, main_run):
    s = X.sensitivity_runs(inp, cfg, main_run, log=lambda m: None)
    assert s["scenario"].iloc[0] == "as configured"
    assert {"hit rule", "mobility segments", "saturated set"} <= set(s["group"])
    assert "saturated: top 10 by pressure" not in set(s["scenario"])       # same as configured: not repeated
    assert "segments: all non-resident visitors" not in set(s["scenario"])


# --------------------------------------------------------------------------- ranking and sheets
def test_ranking_and_profile_sheets(inp, cfg, main_run, tmp_path):
    idx = main_run["index"]
    levels = RM.risk_levels(idx, cuts=tuple(cfg["risk_cuts"]))
    cl = X.build_clusters(idx)
    rank = X.ranking_table(main_run, inp, cfg, levels, cl)
    assert len(rank) == 73 and rank["district"].notna().all()
    assert not rank.loc[rank["already_saturated"], "risk_level"].isin(["Very high", "High"]).any()
    codes = X.select_profiles(rank, "at_risk", 5)
    assert len(codes) == 5 and all(rank.loc[c, "risk_level"] in ("Very high", "High") for c in codes)
    facts = X.profile_sheets(codes, rank, main_run, inp, cfg, tmp_path / "p.pdf", mode="synthetic")
    assert (tmp_path / "p.pdf").stat().st_size > 10_000 and len(facts) == 5


def test_end_to_end_cli_writes_a_bundle_without_counts(tmp_path):
    out = tmp_path / "it3"
    r = subprocess.run([sys.executable, "run_iteration3.py", "--mode", "synthetic", "--out", str(out), "--skip-sensitivity"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((out / "summary.json").read_text())
    assert s["mode"] == "synthetic" and s["validation"]["index_beats_baseline"]
    z = zipfile.ZipFile(out / "Team101C.Iteration3Results.v0.1.zip")
    names = z.namelist()
    assert "summary.md" in names and "profile_sheets.pdf" in names and not any("_inputs" in n for n in names)
    for n in names:
        if n.endswith(".csv"):
            cols = set(pd.read_csv(z.open(n), nrows=1).columns)
            assert not cols & {"visitors", "trips", "viajes", "spill_trips", "inbound_trips"}, (n, cols)


def test_real_mode_without_files_explains_what_to_run(tmp_path):
    cfgp = tmp_path / "c.json"
    base = json.loads((ROOT / "iteration3_config.json").read_text())
    base["paths"]["mobility_monthly"] = str(tmp_path / "nope.csv")
    cfgp.write_text(json.dumps(base))
    r = subprocess.run([sys.executable, "run_iteration3.py", "--config", str(cfgp), "--out", str(tmp_path / "o")],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "aggregate_mobility.py" in r.stdout


def test_real_mode_stops_before_2025_until_decisions_are_confirmed(tmp_path, inp):
    paths = X.write_synthetic_inputs(tmp_path / "files", inp.pop)        # fake files standing in for the real ones
    base = json.loads((ROOT / "iteration3_config.json").read_text())
    base["paths"].update(paths)
    cfgp = tmp_path / "c.json"
    cfgp.write_text(json.dumps(base))
    out = tmp_path / "o"
    cmd = [sys.executable, "run_iteration3.py", "--config", str(cfgp), "--out", str(out), "--skip-sensitivity"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 2 and "STOPPED before the 2025 validation" in r.stdout
    assert (out / "tables" / "weight_check_2023_2024.csv").exists()
    assert not (out / "tables" / "validation_2025.csv").exists()
    base["decisions_confirmed"] = True
    cfgp.write_text(json.dumps(base))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / "tables" / "validation_2025.csv").exists() and (out / "decisions_lock.json").exists()
