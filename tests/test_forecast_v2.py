"""Tests for forecast/v2.py and forecast/run_v2.py (FAKE data only)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import v1 as F
from forecast import v2 as F2
from test_forecast import toy_panel

ROOT = Path(__file__).resolve().parents[1]


def test_two_years_earlier_is_found_by_key_and_weeks_go_728_days_back():
    p, wins = toy_panel()
    tg = F2.targets_v2(wins, p.days[0], p.days[-1]).set_index("target")
    assert tg.loc["summer_2025", "a2_start"] == pd.Timestamp("2023-07-01")
    assert pd.isna(tg.loc["summer_2024", "a2_start"])
    wk = tg[tg["kind"] == "week"].iloc[-1]
    assert (wk["start"] - wk["a2_start"]).days == 728


def test_v1_predictions_are_identical_inside_the_v2_backtest():
    p, wins = toy_panel(noise=0.05)
    tg = F2.targets_v2(wins, p.days[0], p.days[-1])
    ex1 = F.examples(p, tg.drop(columns=["a2_start", "a2_end"]), 14)
    ex2 = F2.examples_v2(p, tg, 14)
    b1 = F.backtest(ex1, [2024, 2025], eval_kinds=("period",))
    b2 = F2.backtest_v2(ex2, [2024, 2025], eval_kinds=("period",))
    assert np.allclose(b1["RADAR"].to_numpy(), b2["RADAR"].to_numpy())
    assert "RADAR v2" in b2


def test_nothing_after_the_cutoff_changes_a_v2_forecast():
    p, wins = toy_panel(noise=0.05)
    tg = F2.targets_v2(wins, p.days[0], p.days[-1])
    ex = F2.examples_v2(p, tg, 14)
    bt = F2.backtest_v2(ex, [2025], eval_kinds=("period",))
    cutoff = pd.Timestamp("2025-07-01") - pd.Timedelta(days=14)
    p.L[p.days >= cutoff] += np.random.default_rng(5).normal(0, 1, p.L[p.days >= cutoff].shape)
    ex_b = F2.examples_v2(p, tg, 14)
    bt_b = F2.backtest_v2(ex_b, [2025], eval_kinds=("period",))
    a = bt[bt["target"] == "summer_2025"]["RADAR v2"].to_numpy()
    b = bt_b[bt_b["target"] == "summer_2025"]["RADAR v2"].to_numpy()
    assert np.allclose(a, b)


def test_last_year_is_weekday_fair():
    """A barri busy only on Saturdays: last year's one-day event fell on a Saturday, this year's on a Monday.
    v1 reads a big uplift last year; the weekday-fair v2 reading sees nothing special."""
    days = pd.date_range("2023-01-01", "2025-08-31", freq="D")
    barris = ["01", "02"]
    L = np.zeros((len(days), 2))
    L[days.dayofweek == 5, 0] = 1.0                       # barri 01 is busy every Saturday, nothing else
    p = F.Panel(days, barris, L, L.mean(axis=1), np.full(L.shape, .4), days.dayofweek.to_numpy(),
                np.ones(len(days), bool), pd.Series(10_000, index=barris))
    wins = pd.DataFrame({"key": ["x", "x"], "kind": "event", "year": [2024, 2025],
                         "start": pd.to_datetime(["2024-06-15", "2025-06-16"]), "end": pd.to_datetime(["2024-06-15", "2025-06-16"]),
                         "scope": "city"})
    assert pd.Timestamp("2024-06-15").dayofweek == 5 and pd.Timestamp("2025-06-16").dayofweek == 0
    tg = F2.targets_v2(wins, days[0], days[-1], weeks=False)
    ex = F2.examples_v2(p, tg, 14).set_index(["target", "barri"])
    v1 = ex.loc[("x_2025", "01"), "ly"]
    v2 = ex.loc[("x_2025", "01"), "ly1_dw"]
    assert v1 > 0.5 and abs(v2) < 1e-9


def test_event_neighbours_decay_with_distance_and_skip_the_host():
    p, _ = toy_panel(n=4)
    dist = pd.DataFrame([[0, 1, 3, 9], [1, 0, 2, 8], [3, 2, 0, 6], [9, 8, 6, 0]], index=p.barris, columns=p.barris, dtype=float)
    wins = pd.DataFrame({"key": ["e"] * 2, "kind": "event", "year": [2024, 2025], "start": pd.to_datetime(["2024-05-10", "2025-05-10"]),
                         "end": pd.to_datetime(["2024-05-11", "2025-05-11"]), "scope": "01"})
    tg = F2.targets_v2(wins, p.days[0], p.days[-1], weeks=False)
    ex = F2.examples_v2(p, tg, 14, dist=dist, near_km=1.5)
    r = ex[ex["target"] == "e_2025"].set_index("barri")["near_event"]
    assert r["01"] == 0 and r["02"] > r["03"] > r["04"] > 0
    assert np.isclose(r["02"], np.exp(-1 / 1.5))


def test_critical_windows_weigh_as_much_as_the_weeks():
    d = pd.DataFrame({"kind": ["week"] * 30 + ["period"] * 10})
    w = F2.critical_weights(d)
    assert np.isclose(w[:30].sum(), w[30:].sum())


def test_coverage_maths_on_a_toy_window():
    # 12 barris; barri 00 is huge and only slightly up, the others small and very up
    barris = [f"{i:02d}" for i in range(12)]
    pop = pd.Series([100_000] + [10_000] * 11, index=barris)
    year_log = np.log(np.array([1.0] * 12))
    actual = np.log(np.array([1.1] + [2.0] * 5 + [1.0] * 6))          # visitors per resident in the window
    bt = pd.DataFrame({"target": "w_2025", "key": "w", "kind": "period", "year": 2025, "lead": 14, "barri": barris,
                       "anchor_log": year_log, "year_log": year_log, "y": actual,
                       "RADAR v2": actual, "RADAR": np.zeros(12), "B2 own last year": np.zeros(12)})
    c = F2.coverage(bt, pop, barris, k=5, lead=14).iloc[0]
    # extra: 00 -> 10,000; 01..05 -> 10,000 each; total 60,000
    assert np.isclose(c["Best possible"], 50_000 / 60_000)
    assert np.isclose(c["RADAR v2"], c["Best possible"])
    assert c["Static map"] >= 10_000 / 60_000                         # picks barri 00 first
    assert np.isclose(c["Random"], 5 / 12)
    assert c["Best possible · hotspots"] == 1.0 and c["RADAR v2 · hotspots"] == 1.0


def test_runner_v2_synthetic_writes_shares_only_and_leaves_v1_seal_alone(tmp_path):
    seal_before = (ROOT / "SEALED_FORECASTS.md").read_text(encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "forecast.run_v2", "--mode", "synthetic", "--seal"], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "Not sealed" in r.stdout
    assert (ROOT / "SEALED_FORECASTS.md").read_text(encoding="utf-8") == seal_before
    out = ROOT / "outputs" / "synthetic" / "forecast_v2"
    j = json.loads((out / "v2.json").read_text())
    cov = j["coverage"]["mean"]
    assert 0 <= cov["RADAR v2"] <= cov["Best possible"] + 1e-9 <= 1 + 1e-9
    assert "SYNTHETIC" in (out / "V2_SHEET.md").read_text()
    lf = pd.read_csv(out / "live" / "live_forecasts_v2.csv")
    v1 = pd.read_csv(ROOT / "outputs" / "synthetic" / "forecast" / "live" / "live_forecasts.csv") \
        if (ROOT / "outputs" / "synthetic" / "forecast" / "live" / "live_forecasts.csv").exists() else None
    assert list(lf.columns) == ["target", "key", "kind", "start", "end", "lead", "barri", "name", "eligible", "host",
                                "has_last_year", "quality_flag", "model_used", "forecast_pct", "seasonal_naive_pct", "rank"]
    if v1 is not None:
        assert set(lf["target"]) == set(v1["target"])
    for col in ("visitors", "count", "trips"):
        assert not any(col in c for c in lf.columns)
    # the dashboard's product files run on v2 and carry the same sealed file
    prod = out / "product"
    assert (prod / "live" / "live_forecasts.csv").read_bytes() == (out / "live" / "live_forecasts_v2.csv").read_bytes()
    pj = json.loads((prod / "forecast.json").read_text())
    assert pj["model"] == "RADAR v2" and pj["live"]["sha256"] == j["live"]["sha256"]
    alb = pd.read_csv(prod / "tables" / "alerts_backtest.csv")
    assert {"level", "actual_level", "vs_average_pct"} <= set(alb.columns)
    from dashboard import build as BD
    html = BD.build("synthetic").read_text(encoding="utf-8")
    assert '"model":"v2"' in html
