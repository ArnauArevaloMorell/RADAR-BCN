"""Tests for forecast_v3.py, uses.py and run_forecast_v3.py (FAKE data only)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import forecast as F
import forecast_v2 as F2
import forecast_v3 as F3
import uses as U
from test_forecast import toy_panel

ROOT = Path(__file__).resolve().parent


def test_neighbour_weights_skip_self_and_far_barris():
    d = pd.DataFrame([[0, 1, 3], [1, 0, 1.5], [3, 1.5, 0]], index=list("abc"), columns=list("abc"), dtype=float)
    w = F3.neighbour_weights(d, 2.0)
    assert w.loc["a", "a"] == 0 and w.loc["a", "c"] == 0
    assert np.isclose(w.loc["a", "b"], 1 / 1.5) and np.isclose(w.loc["b", "c"], 1 / 2.0)


def test_neighbour_pattern_is_the_weighted_mean_of_the_neighbours():
    ex = pd.DataFrame({"target": "t", "lead": 14, "barri": list("abc"), "ly_avg_rel": [1.0, 3.0, np.nan]})
    W = pd.DataFrame([[0, 1, 1], [1, 0, 0], [1, 0, 0]], index=list("abc"), columns=list("abc"), dtype=float)
    out = F3.add_v3_features(ex, None, W).set_index("barri")["ly_nb"]
    assert out["a"] == 3.0 and out["b"] == 1.0 and out["c"] == 1.0


def _toy_weeks():
    p, wins = toy_panel(noise=0.05, n=24)
    tg = F2.targets_v2(wins, p.days[0], p.days[-1])
    ex = F3.add_v3_features(F2.examples_v2(p, tg, 14), None, F3.neighbour_weights(
        pd.DataFrame(np.ones((24, 24)) - np.eye(24), index=p.barris, columns=p.barris), 2.0))
    return p, wins, tg, ex


def test_nothing_after_the_cutoff_changes_a_weekly_forecast_or_its_probability():
    p, wins, tg, ex = _toy_weeks()
    bt = F3.backtest_v3(ex, [2025], 3.0, ("week",), 25, 5)
    t = "week_2025-06-02"
    a = bt[bt["target"] == t][["RADAR v3", "p_v3", "p_clim"]].to_numpy()
    cutoff = pd.Timestamp("2025-06-02") - pd.Timedelta(days=14)
    p.L[p.days >= cutoff] += np.random.default_rng(1).normal(0, 1, p.L[p.days >= cutoff].shape)
    tg2 = F2.targets_v2(wins, p.days[0], p.days[-1])
    ex2 = F3.add_v3_features(F2.examples_v2(p, tg2, 14), None, F3.neighbour_weights(
        pd.DataFrame(np.ones((24, 24)) - np.eye(24), index=p.barris, columns=p.barris), 2.0))
    bt2 = F3.backtest_v3(ex2, [2025], 3.0, ("week",), 25, 5)
    b = bt2[bt2["target"] == t][["RADAR v3", "p_v3", "p_clim"]].to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_probabilities_are_probabilities_and_follow_the_forecast():
    p, wins, tg, ex = _toy_weeks()
    bt = F3.backtest_v3(ex, [2025], 3.0, ("week",), 25, 5).dropna(subset=["p_v3"])
    assert bt["p_v3"].between(0, 1).all() and bt["p_clim"].between(0, 1).all()
    margin = bt["RADAR v3"] + bt["anchor_log"] - bt["year_log"]
    from scipy.stats import spearmanr
    q = pd.qcut(margin, 4, labels=False, duplicates="drop")
    assert bt["p_v3"][q == q.max()].mean() > bt["p_v3"][q == q.min()].mean() + 0.3   # bigger forecast rise, higher chance


def test_seasonal_climatology_only_counts_the_same_time_of_year():
    tr = pd.DataFrame({"kind": "week", "barri": "a", "start": pd.to_datetime(["2024-07-01", "2024-07-08", "2024-01-08"]),
                       "y": [1.0, 1.0, 0.0], "anchor_log": 0.0, "year_log": 0.0})
    flat = F3.climatology(tr, ["a"], 25).iloc[0]
    seas = F3.climatology(tr, ["a"], 25, around="2025-07-03").iloc[0]
    assert np.isclose(flat, (2 + 1) / (3 + 2)) and np.isclose(seas, (2 + 1) / (2 + 2))


def test_crowded_days_and_fund_shares():
    p, _ = toy_panel(noise=0.0, n=6)
    cd = U.crowded_days(p, 2024, 25, p.barris)
    fs = U.fund_shares(cd)
    for c in ("extra_visitors_pct", "residents_x_crowded_pct", "per_resident_pct"):
        assert np.isclose(fs[c].sum(), 100, atol=0.05)
    assert (cd["crowded_days"] <= 366).all()
    assert not any(c in fs.columns for c in ("visitors", "_excess"))


def test_runner_v3_synthetic(tmp_path):
    seal = (ROOT / "SEALED_FORECASTS.md").read_text(encoding="utf-8")
    r = subprocess.run([sys.executable, "-W", "ignore", "run_forecast_v3.py", "--mode", "synthetic", "--seal"], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "Not sealed" in r.stdout
    assert (ROOT / "SEALED_FORECASTS.md").read_text(encoding="utf-8") == seal
    out = ROOT / "outputs" / "synthetic" / "forecast_v3"
    j = json.loads((out / "v3.json").read_text())
    assert j["forecasts"] and all(0 <= v <= 1 for w in j["forecasts"] for v in w["p"].values())
    assert sum(w["kind"] == "week" for w in j["forecasts"]) >= 10
    lf = pd.read_csv(out / "live" / "live_forecasts_v3.csv")
    assert {"p_hotspot", "vs_average_pct"} <= set(lf.columns)
    for c in ("visitors", "count", "trips"):
        assert not any(c in x for x in lf.columns)
    assert "SYNTHETIC" in (out / "V3_SHEET.md").read_text()


def test_dashboard_switches_to_v3_only_by_the_rule():
    import build_dashboard as BD
    j = json.loads((ROOT / "outputs" / "synthetic" / "forecast_v3" / "v3.json").read_text())
    html_auto = BD.build("synthetic").read_text(encoding="utf-8")
    assert f'"model":"{"v3" if j["better_than_v2"] else "v2"}"' in html_auto
    html_v3 = BD.build("synthetic", "v3").read_text(encoding="utf-8")
    assert '"model":"v3"' in html_v3 and '"label":"v3"' in html_v3
    BD.build("synthetic")                                     # leave the default build in place
