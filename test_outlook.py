"""Tests for the recalculation with all data (1.5.1) and the outlook (1.5.2). FAKE data only. Run: pytest -q"""
import functools

import numpy as np
import pandas as pd
import pytest

import eti as E
import outlook as O
import pipeline as P
import riskmap as RM
from test_pipeline import POP, full_run


@functools.lru_cache(maxsize=1)
def rec():
    tv, tc, fm, _ = full_run()
    return P.recalculate(POP, tv, tc, fm)


@functools.lru_cache(maxsize=1)
def outl():
    return O.build_outlook(rec())


# ------------------------------------------------------------------ 1.5.1 recalculation
def test_recalculate_uses_all_data_and_covers_the_city():
    r = rec()
    assert len(r["window"]) == 12 and r["window"][0] == pd.Timestamp("2024-09-01") and r["window"][-1] == pd.Timestamp("2025-08-01")
    assert len(r["saturated"]) == 10 and E.coverage(r["index"]) >= 0.95
    assert r["spill_t"]["month"].max() == pd.Timestamp("2025-08-01")      # the saturated set may use 2023-2025 here


def test_recalculate_ignores_anything_after_the_window_end():
    """Months dated after the end of window/ref must not change the result (no look-ahead beyond what is asked)."""
    tv, tc, fm, _ = full_run()
    kw = dict(ref=("2023-01-01", "2025-02-01"), window=("2024-03-01", "2025-02-01"))
    a = P.recalculate(POP, tv, tc, fm, **kw)["index"]
    late = pd.Timestamp("2025-03-01")
    tv2, fm2, tc2 = tv.copy(), fm.copy(), tc.copy()
    tv2["visitors"], tc2["visitors"] = tv2["visitors"].astype(float), tc2["visitors"].astype(float)
    tv2.loc[tv2["month"] >= late, "visitors"] = tv2.loc[tv2["month"] >= late, "visitors"] * 7.0
    for c in fm2.columns:
        if c not in ("month", "origin", "dest") and pd.api.types.is_numeric_dtype(fm2[c]):
            fm2.loc[fm2["month"] >= late, c] = fm2.loc[fm2["month"] >= late, c] * 5.0
    tc2.loc[tc2["month"] >= late, "visitors"] = tc2.loc[tc2["month"] >= late, "visitors"] * 3.0
    b = P.recalculate(POP, tv2, tc2, fm2, **kw)["index"]
    pd.testing.assert_frame_equal(a, b)


def test_halves():
    h1, h2 = P.halves(("2024-09-01", "2025-08-01"))
    assert len(h1) == len(h2) == 6 and h1[-1] + pd.DateOffset(months=1) == h2[0]
    with pytest.raises(ValueError):
        P.halves(("2024-09-01", "2025-07-01"))            # 11 months
    with pytest.raises(ValueError):
        P.halves(("2025-01-01", "2025-06-01"))            # 6 months: each half would have 3 (< 4)


# ------------------------------------------------------------------ pieces
def test_contributions_add_up_to_the_index():
    r = rec()
    c = O.contributions(r["components"])
    ok = r["index"]["eti"].notna()
    assert np.allclose(c.sum(axis=1)[ok], r["index"]["eti"][ok])


def test_contributions_follow_the_weights():
    r = rec()
    w = {"pressure": 0, "growth": 2, "mix": 1, "spill": 1}
    c = O.contributions(r["components"], w)
    assert (c["c_pressure"].dropna() == 0).all()
    assert np.allclose(c.sum(axis=1)[r["index"]["eti"].notna()], E.composite(r["components"], w)["eti"].dropna())


def test_direction_dead_band_and_unknown():
    d = pd.Series([-2.0, -0.05, 0.0, 0.05, 2.0, np.nan, 0.5, -0.5], index=list("abcdefgh"))
    lab, dead = O.direction(d, band=0.5)
    assert dead > 0
    assert lab["a"] == "Easing" and lab["e"] == "Rising" and lab["c"] == "Stable" and lab["f"] == "Unknown"
    assert lab["b"] == "Stable" and lab["d"] == "Stable"
    assert O.direction(pd.Series([np.nan, np.nan]))[0].eq("Unknown").all()


def test_drivers_text():
    c = pd.DataFrame({"c_pressure": [0.1, 1.2, np.nan], "c_growth": [0.2, 0.9, np.nan], "c_mix": [0.0, 0.3, np.nan],
                      "c_spill": [0.1, 1.5, np.nan], "c_trend": [0.0, 0.0, 0.0]}, index=["quiet", "loud", "none"])
    t = O.drivers_text(c)
    assert t["quiet"].startswith("no single driver")
    assert t["loud"] == "more trips arriving from saturated areas; high visitor pressure"      # top 2, largest first
    assert t["none"] == "no data" or t["none"].startswith("no single driver")
    assert "recent acceleration" in O.drivers_text(pd.DataFrame({"c_growth": [0.0], "c_trend": [0.9]}, index=["x"]))["x"]


# ------------------------------------------------------------------ 1.5.2 outlook
def test_outlook_table_is_complete_and_consistent():
    o = outl(); t = o["table"]
    assert len(t) == 73 and t.index.is_unique
    assert set(t["outlook_level"]) <= set(RM.ORDER)
    assert (t.loc[t["is_saturated"], "outlook_level"] == RM.SATURATED).all()
    assert (t.loc[~t["eti_eligible"] & ~t["is_saturated"], "outlook_level"] == RM.NOT_RATED).all()
    assert (t.loc[t["outlook_level"] == RM.NOT_RATED, "direction"] == "Unknown").all()
    assert set(t.index[t["at_risk"]]) == set(t.index[t["outlook_level"].isin(O.AT_RISK)])
    assert not (t["at_risk"] & t["is_saturated"]).any()
    assert o["objectives"]["n_scenarios"] == 13 * 5 * 3
    rk = t["outlook_rank"]
    assert rk[t["is_saturated"] | ~t["eti_eligible"]].isna().all() and rk.min() == 1 and rk.max() <= t["eti_eligible"].sum()
    assert (t.loc[t["outlook_level"] == "Very high", "outlook_rank"] <= t.loc[t["outlook_level"] == "Low", "outlook_rank"].min()).all()


def test_confidence_labels_follow_the_agreement_thresholds():
    t = outl()["table"]
    rated = t[t["outlook_level"] != RM.NOT_RATED]
    assert rated["level_agreement"].between(0, 1).all()
    assert (rated.loc[rated["level_agreement"] >= O.CONF_HIGH, "confidence"] == "High").all()
    assert (rated.loc[rated["level_agreement"] < O.CONF_MED, "confidence"] == "Low").all()
    mid = rated[(rated["level_agreement"] >= O.CONF_MED) & (rated["level_agreement"] < O.CONF_HIGH)]
    assert (mid["confidence"] == "Medium").all()
    assert (rated[["rank_p10", "rank_p90"]].dropna().eval("rank_p10 <= rank_p90")).all()


def test_zero_trend_weight_means_the_outlook_is_the_current_level():
    o = O.build_outlook(rec(), trend_weight=0.0)["table"]
    assert (o["outlook_level"] == o["risk_level_now"]).all()
    assert np.allclose(o["projected"].dropna(), o["eti"].dropna())


def test_trend_sensitivity_rows():
    o = outl(); ts = o["trend_sensitivity"].reset_index(drop=True); t = o["table"]
    assert list(ts["trend_weight"]) == [0.0, 1.0, 2.0]
    assert ts.loc[ts.trend_weight == 0.0, "n_at_risk"].iloc[0] == int(t["risk_level_now"].isin(O.AT_RISK).sum())
    default = ts[ts.trend_weight == O.TREND_WEIGHT].iloc[0]
    assert default["left_vs_default"] == [] and default["joined_vs_default"] == [] and default["n_at_risk"] == int(t["at_risk"].sum())


def test_a_barri_that_accelerates_in_the_second_half_is_rising():
    tv, tc, fm, _ = full_run()
    t0 = outl()["table"]
    cand = [c for c in t0.index[t0["eti_eligible"] & ~t0["is_saturated"]] if t0.loc[c, "direction"] == "Stable"][0]
    tv2 = tv.copy()
    tv2["visitors"] = tv2["visitors"].astype(float)       # int64 column: a x1.8 factor must not be refused
    m = (tv2["barrio"] == cand) & (tv2["month"] >= pd.Timestamp("2025-03-01"))
    tv2.loc[m, "visitors"] = tv2.loc[m, "visitors"] * 1.8
    t1 = O.build_outlook(P.recalculate(POP, tv2, tc, fm, saturated=rec()["saturated"]))["table"]
    assert t1.loc[cand, "delta"] > t0.loc[cand, "delta"] + 0.5
    assert t1.loc[cand, "direction"] == "Rising"
    assert t1.loc[cand, "eti_h2"] > t0.loc[cand, "eti_h2"] and abs(t1.loc[cand, "eti_h1"] - t0.loc[cand, "eti_h1"]) < 0.5


def test_persistence_and_determinism():
    p = outl()["persistence"]
    assert list(p.index) == ["ETI", "pressure", "growth", "mix", "spill"] and p.between(-1, 1).all()
    pd.testing.assert_frame_equal(outl()["table"], O.build_outlook(rec())["table"])


def test_objectives_report_the_robust_count():
    ob = outl()["objectives"]; t = outl()["table"]
    assert set(ob["objective_1_robust_outside_ciutat_vella"]) <= set(ob["objective_1_at_risk_outside_ciutat_vella"])
    assert all(t.loc[c, "confidence"] in ("High", "Medium") for c in ob["objective_1_robust_outside_ciutat_vella"])
    assert not any(c in E.CIUTAT_VELLA for c in ob["objective_1_at_risk_outside_ciutat_vella"])
    assert ob["objective_4_coverage"] >= 0.95
