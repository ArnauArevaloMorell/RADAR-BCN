"""Tests for actions.py: alert levels follow the fixed rules, and the validation scores them honestly."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import actions as A

CFG = json.loads((Path(__file__).resolve().parent / "action_config.json").read_text(encoding="utf-8"))


def window(anchor, pred, target="w", lead=14, kind="period", key="summer", host=None):
    n = len(anchor)
    return pd.DataFrame({"target": target, "lead": lead, "kind": kind, "key": key, "barri": [f"{i:02d}" for i in range(1, n + 1)],
                         "anchor_log": anchor, "pred": pred, "y": pred, "host": host if host is not None else [0] * n})


def test_levels_follow_the_fixed_rules():
    n = 40
    anchor = np.linspace(0, 3.9, n)                       # barri 40 is the most loaded, barri 01 the least
    pred = np.zeros(n)
    pred[39] = 0.10                                        # most loaded and rising -> ACT
    pred[38] = -0.20                                       # very loaded but falling -> WATCH (steady/falling top load)
    pred[0] = 1.00                                         # least loaded, extreme surge -> ACT
    pred[1] = 0.60                                         # strong surge (top 10%) -> PREPARE
    pred[2] = 0.40
    pred[3] = 0.30                                         # surge in the top 25% -> WATCH
    lv = A.assign(window(anchor, pred), "pred", {f"{i:02d}" for i in range(1, n + 1)}, CFG).set_index("barri")["level"]
    # surge percentiles among 40 barris: 01 = 1.0, 02 = 0.975, 03 = 0.95 (>= p95: ACT), 04 = 0.925 (>= p90: PREPARE)
    assert lv["40"] == "act" and lv["39"] == "watch" and lv["01"] == "act" and lv["03"] == "act"
    assert lv["04"] == "prepare" and lv["20"] == "normal"


def test_usual_suspects_are_the_most_loaded_barris_whatever_the_forecast():
    n = 40
    rng = np.random.default_rng(1)
    lv = A.assign(window(np.linspace(0, 3.9, n), rng.normal(0, 1, n)), None, {f"{i:02d}" for i in range(1, n + 1)}, CFG)
    alerted = set(lv.loc[lv["level"].isin(A.ALERT), "barri"])
    assert alerted == {f"{i:02d}" for i in range(30, n + 1)}             # load percentile >= 0.75 (rank/n), whatever the forecast


def test_unrated_barris_never_get_a_level():
    n = 20
    lv = A.assign(window(np.linspace(0, 1, n), np.linspace(1, 0, n)), "pred", {f"{i:02d}" for i in range(3, n + 1)}, CFG)
    assert (lv.set_index("barri").loc[["01", "02"], "level"] == "not rated").all()


def test_a_perfect_forecast_scores_perfectly_and_the_usual_suspects_catch_no_new_hotspot():
    rng = np.random.default_rng(2)
    frames = []
    for t in range(6):
        w = window(rng.normal(0, 1, 50), rng.normal(0, 0.3, 50), target=f"w{t}")
        w["RADAR"] = w["y"]
        w["B2 own last year"] = rng.normal(0, 0.3, 50)
        frames.append(w)
    bt = pd.concat(frames, ignore_index=True)
    v = A.validate(bt, set(bt["barri"]), CFG)
    s = v["summary"]
    assert s["RADAR"]["precision"] == 1 and s["RADAR"]["recall"] == 1 and s["RADAR"]["new_recall"] == 1
    assert s["usual suspects"]["new_hits"] == 0 and s["usual suspects"]["new_hotspots"] > 0


def test_measures_depend_on_level_and_context():
    assert A.measures("normal", "summer", CFG) == []
    assert A.measures("watch", "summer", CFG) == CFG["measures"]["watch"]["any"]
    assert A.measures("act", "event_host", CFG) == CFG["measures"]["act"]["event_host"]
    assert A.measures("prepare", "unknown", CFG) == CFG["measures"]["prepare"]["other"]
    assert A.context("event", "mwc", 1) == "event_host" and A.context("event", "mwc", 0) == "event_nearby"
    assert A.context("period", "christmas", 0) == "christmas" and A.context("week", "week", 0) == "other"
