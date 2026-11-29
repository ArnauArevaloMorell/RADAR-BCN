"""Tests for impact/model.py and impact/run.py (FAKE data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from impact import model as IM

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config" / "impact_config.json").read_text(encoding="utf-8"))


def test_categories_match_catalan_area_names_without_accents_or_case():
    iris = pd.DataFrame({"day": pd.to_datetime(["2024-01-01"] * 4), "barri": ["01"] * 4, "type": ["Incidència"] * 4,
                         "area": ["Neteja i residus", "SOROLL", "Convivència i civisme", "Mobilitat"], "requests": [3, 2, 1, 5]})
    c, m = IM.categorise(iris, CFG)
    assert c["cleaning"].tolist() == [True, False, False, False] and c["noise"].tolist() == [False, True, False, False]
    assert c["civic"].tolist() == [False, False, True, False] and c["tourism_sensitive"].sum() == 3 and c["all"].all()


def test_window_uplift_compares_the_window_with_the_year_before_it():
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    M = pd.DataFrame({"01": 2.0, "02": 0.1}, index=days)
    M.loc["2024-07-01":"2024-07-10", "01"] = 5.0
    u = IM.window_uplift(M, "2024-07-01", "2024-07-10", CFG)
    k = CFG["pseudocount_per_day"]
    assert abs(u["01"] - np.log((5 + k) / (2 + k))) < 1e-9
    assert np.isnan(u["02"])                                       # baseline below min_baseline_per_day


def test_elasticity_recovers_a_planted_slope_and_removes_window_effects():
    rng = np.random.default_rng(1)
    rows = []
    for t in range(12):
        x = rng.normal(0, 0.3, 60)
        rows.append(pd.DataFrame({"target": f"w{t}", "x": x, "u": 0.5 * x + rng.normal(0, 0.05, 60) + rng.normal(0, 1)}))
    el = IM.elasticity(pd.concat(rows, ignore_index=True), n=300)
    assert abs(el["slope"] - 0.5) < 0.05 and el["ci90"][0] < 0.5 < el["ci90"][1]
    assert abs(el["plus10_pct"] - (1.1 ** 0.5 - 1) * 100) < 0.5


@pytest.fixture(scope="module")
def synthetic_impact():
    if not (ROOT / "outputs" / "synthetic" / "forecast" / "tables" / "alerts_backtest.csv").exists():
        subprocess.run([sys.executable, "-m", "forecast.run_v1", "--mode", "synthetic"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "impact.run", "--mode", "synthetic"], cwd=ROOT, check=True, capture_output=True)
    return json.loads((ROOT / "outputs" / "synthetic" / "impact" / "impact.json").read_text())


def test_runner_finds_the_planted_effect(synthetic_impact):
    r = synthetic_impact["results"]["tourism_sensitive"]
    assert synthetic_impact["q1_success"] and r["mean_spearman"] > 0
    assert abs(r["elasticity"]["plus10_pct"] - (1.1 ** 0.6 - 1) * 100) < 2.0      # planted elasticity 0.6
