"""Tests for forecast/v1.py and forecast/run_v1.py (FAKE data only)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast import v1 as F

ROOT = Path(__file__).resolve().parents[1]


def toy_panel(seed=0, n=30, repeat_shape=True, noise=0.02):
    """Barris with a fixed seasonal shape: each has its own summer and Easter multiplier, identical every year."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", "2025-08-31", freq="D")
    barris = [f"{i:02d}" for i in range(1, n + 1)]
    base = rng.normal(-1.5, 0.5, n)
    summer_amp = rng.uniform(0.0, 0.6, n)
    easter_amp = rng.uniform(0.0, 0.4, n)
    L = np.tile(base, (len(days), 1)) + rng.normal(0, noise, (len(days), n))
    summer = (days.month >= 7) & (days.month <= 8)
    easter = np.zeros(len(days), bool)
    for a, b in (("2023-04-02", "2023-04-10"), ("2024-03-24", "2024-04-01"), ("2025-04-13", "2025-04-21")):
        easter |= (days >= a) & (days <= b)
    if not repeat_shape:
        summer_amp = np.vstack([rng.permutation(summer_amp) for _ in days.year.unique()])
    for i, y in enumerate(sorted(days.year.unique())):
        m = days.year == y
        amp = summer_amp if repeat_shape else summer_amp[i]
        L[m & summer] += amp
    L[easter] += easter_amp
    ordinary = ~(summer | easter)
    pop = pd.Series(10_000, index=barris)
    p = F.Panel(days, barris, L, L.mean(axis=1), np.full(L.shape, 0.4), days.dayofweek.to_numpy(), ordinary, pop)
    wins = pd.DataFrame({"key": ["summer"] * 3 + ["easter"] * 3, "kind": "period", "year": [2023, 2024, 2025] * 2,
                         "start": pd.to_datetime(["2023-07-01", "2024-07-01", "2025-07-01", "2023-04-02", "2024-03-24", "2025-04-13"]),
                         "end": pd.to_datetime(["2023-08-31", "2024-08-31", "2025-08-31", "2023-04-10", "2024-04-01", "2025-04-21"]),
                         "scope": "city"})
    return p, wins


def test_easter_is_matched_to_last_years_easter_and_weeks_to_364_days_earlier():
    p, wins = toy_panel()
    tg = F.targets(wins, p.days[0], p.days[-1]).set_index("target")
    assert tg.loc["easter_2024", "a_start"] == pd.Timestamp("2023-04-02")
    assert tg.loc["easter_2025", "a_start"] == pd.Timestamp("2024-03-24")
    assert pd.isna(tg.loc["easter_2023", "a_start"])
    wk = tg[tg["kind"] == "week"].iloc[60]
    assert (wk["start"] - wk["a_start"]).days == 364


def test_a_repeated_seasonal_shape_is_forecast_exactly_by_the_seasonal_baseline():
    p, wins = toy_panel(noise=0.0)
    tg = F.targets(wins, p.days[0], p.days[-1], weeks=False)
    ex = F.examples(p, tg, lead=14)
    r = ex[ex["target"] == "summer_2025"]
    assert np.allclose(r["ly"], r["y"], atol=1e-9)


def test_radar_ranks_the_risers_when_the_shape_repeats():
    p, wins = toy_panel()
    tg = F.targets(wins, p.days[0], p.days[-1])
    ex = F.examples(p, tg, lead=14)
    sc = F.score(F.backtest(ex, [2024, 2025]), p.barris, k=5)
    s = sc[sc["target"].isin(["summer_2024", "summer_2025"])].pivot_table(index="target", columns="model", values="spearman")
    assert (s["RADAR"] > 0.8).all() and (s["B2 own last year"] > 0.8).all()


def test_nothing_after_the_cutoff_changes_a_forecast():
    p, wins = toy_panel()
    tg = F.targets(wins, p.days[0], p.days[-1])
    ex = F.examples(p, tg, lead=14)
    bt = F.backtest(ex, [2025]).query("target == 'summer_2025'")
    cut = pd.Timestamp("2025-07-01") - pd.Timedelta(days=14)
    L2 = p.L.copy()
    L2[p.days >= cut] += np.random.default_rng(9).normal(0, 1.0, L2[p.days >= cut].shape)
    p2 = F.Panel(p.days, p.barris, L2, L2.mean(axis=1), p.intl, p.weekday, p.ordinary, p.pop)
    bt2 = F.backtest(F.examples(p2, tg, lead=14), [2025]).query("target == 'summer_2025'")
    for m in F.MODELS:
        assert np.allclose(bt[m].to_numpy(), bt2[m].to_numpy())
    assert not np.allclose(bt["y"].to_numpy(), bt2["y"].to_numpy())       # the outcome did change


def test_a_forecast_equal_for_every_barri_has_no_ranking():
    p, wins = toy_panel()
    tg = F.targets(wins, p.days[0], p.days[-1])
    sc = F.score(F.backtest(F.examples(p, tg, lead=14), [2025]), p.barris)
    assert (sc.loc[sc["model"].isin(["B0 no change", "B1 city last year"]), "spearman"] == 0).all()


def test_training_never_uses_a_window_that_ends_after_the_cutoff():
    p, wins = toy_panel()
    tg = F.targets(wins, p.days[0], p.days[-1])
    ex = F.examples(p, tg, lead=14)
    bt = F.backtest(ex, [2024, 2025])
    for (t, lead), g in bt.groupby(["target", "lead"]):
        cutoff = ex.loc[(ex["target"] == t) & (ex["lead"] == lead), "cutoff"].iloc[0]
        assert g["n_train_windows"].iloc[0] == ex[(ex["lead"] == lead) & (ex["end"] < cutoff)]["target"].nunique()


@pytest.fixture(scope="module")
def synthetic_run():
    subprocess.run([sys.executable, "-m", "forecast.run_v1", "--mode", "synthetic"], cwd=ROOT, check=True,
                   capture_output=True)
    return ROOT / "outputs" / "synthetic" / "forecast"


def test_runner_writes_the_sheet_and_no_counts(synthetic_run):
    assert (synthetic_run / "FORECAST_SHEET.md").exists()
    js = json.loads((synthetic_run / "forecast.json").read_text())
    assert "success" in js
    alert_levels = {"level", "actual_level", "usual_suspects_level"}          # alert levels, not visitor levels
    for f in list((synthetic_run / "tables").glob("*.csv")) + list((synthetic_run / "live").glob("*.csv")):
        cols = [c.lower() for c in pd.read_csv(f, nrows=1).columns if c.lower() not in alert_levels]
        assert not any(k in c for c in cols for k in ("visitors", "trips", "count", "population", "level", "anchor")), f.name


def test_alerts_never_change_the_sealed_forecast_file(synthetic_run):
    cols = pd.read_csv(synthetic_run / "live" / "live_forecasts.csv", nrows=1).columns.tolist()
    assert cols == ["target", "key", "kind", "start", "end", "lead", "barri", "name", "eligible", "host", "has_last_year",
                    "quality_flag", "model_used", "forecast_pct", "seasonal_naive_pct", "rank"]
    assert (synthetic_run / "live" / "alerts_live.csv").exists() and (synthetic_run / "tables" / "alerts_backtest.csv").exists()


def test_live_forecast_covers_future_windows_from_the_last_data_day_only():
    p, wins = toy_panel()
    fut = pd.DataFrame({"key": ["summer"], "kind": ["period"], "year": [2026], "start": [pd.Timestamp("2026-07-01")],
                        "end": [pd.Timestamp("2026-08-31")], "scope": ["city"], "check": ["ok"]})
    allw = pd.concat([wins.assign(check="ok"), fut], ignore_index=True)
    future = F.live_targets(allw, p.days[-1], "2026-08-31")
    assert future["target"].tolist() == ["summer_2026"]
    assert future["a_start"].iloc[0] == pd.Timestamp("2025-07-01")
    assert future["lead"].iloc[0] == (pd.Timestamp("2026-07-01") - pd.Timestamp("2025-09-01")).days
    lf = F.live_forecast(p, F.targets(wins, p.days[0], p.days[-1]), future)
    assert len(lf) == len(p.barris) and lf["radar"].notna().all()
    # the barris with the biggest summer shape last year are forecast to rise most
    from scipy.stats import spearmanr
    ly = F.examples(p, F.targets(wins, p.days[0], p.days[-1], weeks=False), lead=14).query("target == 'summer_2025'")
    assert spearmanr(lf.set_index("barri")["radar"].reindex(ly["barri"]), ly["y"])[0] > 0.8


def test_dashboard_builds_from_the_synthetic_run_and_carries_no_counts(synthetic_run):
    from dashboard import build as BD
    f = BD.build("synthetic")
    html = f.read_text(encoding="utf-8")
    payload = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0].replace("<\\/", "</"))
    assert payload["mode"] == "synthetic" and len(payload["geo"]["features"]) == 73
    assert {"acc", "horizon", "footprints", "new", "xmas", "recurring", "sealed", "limits"} <= set(payload["ins"])
    assert payload["ins"]["acc"]["topk"] is not None and payload["ins"]["new"]["n_windows"] > 0
    assert any(w["group"] == "sealed" for w in payload["windows"]) and any(w["group"] == "backtest" for w in payload["windows"])
    keys = set()
    def walk(x):
        if isinstance(x, dict):
            keys.update(x.keys()); [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x]
    walk({k: v for k, v in payload.items() if k not in ("names", "geo")})
    assert not any(k in str(c).lower() for c in keys for k in ("visitors", "trips", "count", "population"))


def test_seal_is_refused_for_synthetic_runs(tmp_path, monkeypatch):
    from forecast import run_v1 as RF
    import types
    before = (ROOT / "SEALED_FORECASTS.md").read_text(encoding="utf-8")
    RF.seal({"sha256": "x", "unverified": [], "n_windows": 1, "windows": [], "data_end": "2025-08-31"}, "abc",
            types.SimpleNamespace(mode="synthetic", exclude_unverified=False))
    assert (ROOT / "SEALED_FORECASTS.md").read_text(encoding="utf-8") == before


def test_a_data_break_is_flagged_and_seasonal_shapes_are_not():
    p, _ = toy_panel()
    assert F.quality_flags(p).empty                       # repeated summer/Easter shapes are not breaks
    L2 = p.L.copy()
    j = p.barris.index("05")
    L2[p.days >= pd.Timestamp("2025-01-01"), j] += np.log(3.0)       # the barri's level triples overnight
    p2 = F.Panel(p.days, p.barris, L2, p.Lc, p.intl, p.weekday, p.ordinary, p.pop)
    q = F.quality_flags(p2)
    assert q["barri"].tolist() == ["05"]
    assert q.loc[0, "first_month"] == "2025-01" and q.loc[0, "largest_change_pct"] > 150
