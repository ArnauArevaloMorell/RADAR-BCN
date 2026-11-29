"""Tests for forecast/actions.py: alert levels follow the fixed rules, and the validation scores them honestly."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import actions as A

CFG = json.loads((Path(__file__).resolve().parents[1] / "config" / "action_config.json").read_text(encoding="utf-8"))


def window(anchor, pred, target="w", lead=14, kind="period", key="summer", host=None, year=None):
    """year_log defaults to the anchor, so vs_average_pct = exp(pred) - 1."""
    n = len(anchor)
    anchor = np.asarray(anchor, float)
    return pd.DataFrame({"target": target, "lead": lead, "kind": kind, "key": key, "barri": [f"{i:02d}" for i in range(1, n + 1)],
                         "anchor_log": anchor, "year_log": anchor if year is None else year, "pred": pred, "y": pred,
                         "host": host if host is not None else [0] * n})


ALL40 = {f"{i:02d}" for i in range(1, 41)}


def test_a_busy_barri_below_its_average_day_never_gets_prepare_or_act():
    anchor = np.linspace(0, 3.9, 40)                      # barri 40 is the most loaded
    pred = np.zeros(40)
    pred[39] = 0.20                                        # most loaded, +22% vs its average, rising -> ACT
    pred[38] = -0.05                                       # very loaded but below its average day -> only WATCH (always busy)
    pred[0] = 1.00                                         # least loaded, +172%, extreme surge -> ACT
    lv = A.assign(window(anchor, pred), "pred", ALL40, CFG).set_index("barri")
    assert lv.loc["40", "level"] == "act" and lv.loc["39", "level"] == "watch" and lv.loc["01", "level"] == "act"
    assert lv.loc["20", "level"] == "normal"                # at its average day, not loaded
    assert abs(lv.loc["40", "vs_average_pct"] - 22.1) < 0.5


def test_fifty_percent_above_its_average_day_is_at_least_prepare_even_when_the_whole_city_is_up():
    anchor = np.linspace(0, 3.9, 40)
    pred = np.full(40, 0.60)                               # the whole city +82%
    pred[5] = 0.45                                         # +57% vs its own average, but below the city -> PREPARE
    pred[6] = 0.05                                         # +5%: below the gate -> not PREPARE/ACT
    lv = A.assign(window(anchor, pred), "pred", ALL40, CFG).set_index("barri")["level"]
    assert lv["06"] == "prepare" and lv["07"] not in A.ALERT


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
