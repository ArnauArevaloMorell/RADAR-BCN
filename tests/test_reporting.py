"""Tests for forecast/score_sealed.py, dashboard/report.py and pipeline/run_all.py (FAKE data only)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import v1 as F
from forecast import score_sealed as SS
from test_forecast import toy_panel

ROOT = Path(__file__).resolve().parents[1]


def test_a_perfect_sealed_forecast_scores_one_and_uses_the_forecast_time_anchor():
    p, _ = toy_panel(noise=0.03, n=30)
    lead = (pd.Timestamp("2025-07-01") - pd.Timestamp("2025-05-01")).days      # pretend the old data ended 30 Apr 2025
    lf = pd.DataFrame({"target": "summer_2025", "key": "summer", "kind": "period", "start": "2025-07-01", "end": "2025-08-31",
                       "lead": lead, "barri": p.barris, "rank": 1.0})
    cfg = {"anchor_days": 28, "min_window_coverage": 0.8}
    act = SS.actuals(p, lf, cfg)
    assert len(act) == 30
    ex = F.examples(p, pd.DataFrame([{"target": "summer_2025", "key": "summer", "kind": "period", "year": 2025,
                                      "start": pd.Timestamp("2025-07-01"), "end": pd.Timestamp("2025-08-31"), "scope": "city",
                                      "a_start": pd.NaT, "a_end": pd.NaT}]), lead, 28, 0.8, fallback=True)
    assert ex["cutoff"].iloc[0] == pd.Timestamp("2025-05-01")
    lf2 = lf.merge(act[["barri", "y"]], on="barri")
    lf2["forecast_pct"] = (np.exp(lf2.pop("y")) - 1) * 100
    lf2["seasonal_naive_pct"] = 0.0
    sc = SS.score_file(lf2, act, 10, 25)
    assert np.isclose(sc["spearman"].iloc[0], 1.0) and sc["top10"].iloc[0] == 1.0


def test_windows_not_yet_in_the_data_are_not_scored():
    p, _ = toy_panel(n=20)
    lf = pd.DataFrame({"target": "x_2026", "key": "x", "kind": "event", "start": "2026-03-01", "end": "2026-03-03", "lead": 200,
                       "barri": p.barris, "rank": 1.0})
    assert SS.actuals(p, lf, {"anchor_days": 28, "min_window_coverage": 0.8}).empty


def test_report_builds_on_synthetic_outputs_and_says_what_is_missing(tmp_path):
    from dashboard import report as BR
    f = BR.build("synthetic", "Test team")
    h = f.read_text(encoding="utf-8")
    for s in ("1 · The problem and the idea", "3 · Method", "4 · Results", "6 · Limits", "SYNTHETIC DATA", "Rules fixed before each real run"):
        assert s in h, s
    assert "e11edd9eb47a" in h or "forecast_config.json" in h


def test_run_all_rejects_unknown_steps():
    r = subprocess.run([sys.executable, "-m", "pipeline.run_all", "--only", "nope"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "Unknown steps" in (r.stderr + r.stdout)
