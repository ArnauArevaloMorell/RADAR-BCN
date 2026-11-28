"""Tests for forecast.py and run_forecast.py (FAKE data only)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import forecast as F

ROOT = Path(__file__).resolve().parent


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
    subprocess.run([sys.executable, str(ROOT / "run_forecast.py"), "--mode", "synthetic"], cwd=ROOT, check=True,
                   capture_output=True)
    return ROOT / "outputs" / "synthetic" / "forecast"


def test_runner_writes_the_sheet_and_no_counts(synthetic_run):
    assert (synthetic_run / "FORECAST_SHEET.md").exists()
    js = json.loads((synthetic_run / "forecast.json").read_text())
    assert "success" in js
    for f in (synthetic_run / "tables").glob("*.csv"):
        cols = [c.lower() for c in pd.read_csv(f, nrows=1).columns]
        assert not any(k in c for c in cols for k in ("visitors", "trips", "count", "population", "level")), f.name
