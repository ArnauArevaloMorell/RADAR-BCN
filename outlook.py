"""RADAR-BCN | WBS 1.5.2 | Outlook and drivers: risk outlook for Sep 2025 - Aug 2026, with the expected direction,
the main drivers and the uncertainty of every barri.

What the Work Plan asks for (and what it rules out):
  asks   : a risk LEVEL, an expected DIRECTION, the main DRIVERS and the UNCERTAINTY of each barri
  rules out: visitor counts, daily forecasts; and it says the outlook "cannot be checked with the available data".
  assumes  : "the trends observed in 2023-2025 continue into the following year".
So this is a scenario read of the validated index, not a forecast model, and it is labelled as unvalidated.

How each part is built (every constant below is a team decision, none was tuned on 2025):
  level      risk level (riskmap.risk_levels) of the PROJECTED score  projected = ETI + trend_weight * delta
  delta      ETI of the 2nd half of the window minus ETI of the 1st half (6 months each, each against the same
             months a year earlier). Scores are z-scores across barris, so delta is movement RELATIVE to the other
             barris: "Rising" means gaining on the rest, not "more visitors".
  direction  Rising / Stable / Easing; Stable = |delta| inside a dead band of `DEAD_BAND` x the robust spread of delta
  trend_weight  how many half-years of the same relative change are carried forward. 2 = full linear continuation to
             the middle of the outlook year; 0 = no change. Default 1 = half of the trend persists (damped on purpose:
             delta comes from two half-years only).
  drivers    contribution of each component to the score (weight x z / sum of weights); named when >= DRIVER_MIN
  uncertainty  the outlook level is recomputed under SCENARIOS: every month of the window left out in turn, every
             component left out in turn, trend_weight in {0, 1, 2}. Confidence = share of scenarios that agree with
             the reported level (High >= 80%, Medium >= 50%, else Low). It measures sensitivity to our own choices
             and to individual months; it is NOT a probability that the barri will saturate.
Held fixed in every scenario: the saturated set S and the benchmark. Not covered: errors in the Telefonica data,
a change of regime after Aug 2025 (new regulation, events), and the 8-month limit of the validation.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import eti as E
import pipeline as P
import riskmap as RM

TREND_WEIGHT = 1.0
TREND_WEIGHTS = (0.0, 1.0, 2.0)      # scenarios
DEAD_BAND = 0.5                      # x robust spread (1.4826 MAD) of delta
DRIVER_MIN = 0.25                    # minimum contribution (in z units) to be named as a driver
CONF_HIGH, CONF_MED = 0.80, 0.50
AT_RISK = ("Very high", "High")

DRIVER_TEXT = {"pressure": "high visitor pressure", "growth": "fast growth in visitors",
               "mix": "visitor mix shifting towards international visitors and tourists",
               "spill": "more trips arriving from saturated areas",
               "trend": "recent acceleration (score rising between the two halves of the window)"}


# --------------------------------------------------------------------------- pieces
def contributions(comp: pd.DataFrame, weights: Optional[dict] = None) -> pd.DataFrame:
    """Contribution of each component to the index: weight x z / sum of the weights of the components available."""
    w = {**E.DEFAULT_WEIGHTS, **(weights or {})}
    z = pd.DataFrame({c: comp[E.Z_COLS[c]] for c in E.COMPONENTS})
    wt = pd.Series({c: float(w[c]) for c in E.COMPONENTS})
    den = (z.notna() * wt).sum(axis=1).replace(0, np.nan)
    return (z * wt).div(den, axis=0).add_prefix("c_")


def drivers_text(contrib: pd.DataFrame, top: int = 2, min_contrib: float = DRIVER_MIN) -> pd.Series:
    """'fast growth in visitors; more trips arriving from saturated areas' (the largest positive contributions).
    A `c_trend` column (trend_weight x delta, same units as the contributions, which add up to the ETI) lets the
    trend be named too: a barri whose outlook level comes mostly from extrapolation says so."""
    c = contrib.rename(columns=lambda s: s[2:])
    out = {}
    for code, r in c.iterrows():
        r = r.dropna().sort_values(ascending=False)
        r = r[r >= min_contrib].head(top)
        out[code] = ("; ".join(DRIVER_TEXT[k] for k in r.index) if len(r)
                     else ("no data" if c.loc[code].isna().all() else "no single driver (moderate on all components)"))
    return pd.Series(out, name="drivers")


def direction(delta: pd.Series, band: float = DEAD_BAND) -> tuple:
    """(Rising | Stable | Easing | Unknown per barri, dead band in z units)."""
    d = delta.dropna()
    spread = float((d - d.median()).abs().median() * 1.4826) if len(d) else np.nan
    dead = band * spread if spread == spread else np.nan
    lab = pd.Series("Unknown", index=delta.index, dtype=object)
    if dead == dead:
        lab[delta > dead] = "Rising"
        lab[delta < -dead] = "Easing"
        lab[delta.abs() <= dead] = "Stable"
    return lab.rename("direction"), dead


def _delta(idx_a: pd.DataFrame, idx_b: pd.DataFrame) -> pd.Series:
    """ETI(second half) - ETI(first half), only for barris that are eligible in both halves."""
    ok = idx_a["eti_eligible"] & idx_b["eti_eligible"]
    return (idx_b["eti"] - idx_a["eti"]).where(ok).rename("delta")


def _levels(idx: pd.DataFrame, projected: pd.Series, cuts) -> pd.Series:
    return RM.risk_levels(idx.assign(projected=projected), cuts=cuts, score_col="projected")


def persistence(idx1: pd.DataFrame, idx2: pd.DataFrame) -> pd.Series:
    """Spearman correlation between the first and second half of the window, per component and for the ETI: how much
    of the ranking in H1 is still there in H2. The outlook assumes trends persist; this is the nearest check on that."""
    ok = idx1["eti_eligible"] & idx2["eti_eligible"]
    out = {}
    for name, col in [("ETI", "eti")] + [(c, E.Z_COLS[c]) for c in E.COMPONENTS]:
        d = pd.concat([idx1[col][ok], idx2[col][ok]], axis=1).dropna()
        out[name] = float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]) if len(d) >= 8 else np.nan
    return pd.Series(out, name="spearman_h1_vs_h2")


# --------------------------------------------------------------------------- the outlook
def build_outlook(rec: dict, weights: Optional[dict] = None, trend_weight: float = TREND_WEIGHT, cuts=RM.CUTS,
                  trend_weights: Iterable[float] = TREND_WEIGHTS, band: float = DEAD_BAND) -> dict:
    """`rec` = pipeline.recalculate output. Returns {table, persistence, dead_band, trend_sensitivity, scenario_levels, objectives}."""
    vp, cp, spill_t, sat, win = rec["vp"], rec["cp"], rec["spill_t"], rec["saturated"], rec["window"]
    weights = weights if weights is not None else rec.get("weights")
    base_w = {**E.DEFAULT_WEIGHTS, **(weights or {})}
    h1, h2 = P.halves(win)
    comp = rec["components"]
    comp1, comp2 = (P.components_for(vp, cp, spill_t, sat, h) for h in (h1, h2))

    idx = E.composite(comp, base_w)
    idx1, idx2 = E.composite(comp1, base_w), E.composite(comp2, base_w)
    delta = _delta(idx1, idx2)
    direc, dead = direction(delta, band)
    projected = idx["eti"] + trend_weight * delta.reindex(idx.index).fillna(0.0)
    now = RM.risk_levels(idx)
    outlook = _levels(idx, projected, cuts)

    # ---- scenarios: month left out x component left out x trend weight
    tws = tuple(dict.fromkeys([trend_weight, *trend_weights]))
    comps_by_drop = {None: comp}
    for m in win:
        comps_by_drop[m] = P.components_for(vp, cp, spill_t, sat, win.drop(m))
    rows, ranks, sens, meta = [], [], [], []
    for drop, cm in comps_by_drop.items():
        for dc in (None, *E.COMPONENTS):
            w = {**base_w, **({dc: 0.0} if dc else {})}
            ix = E.composite(cm, w)
            d_s = _delta(E.composite(comp1, w), E.composite(comp2, w))
            for tw in tws:
                proj = ix["eti"] + tw * d_s.reindex(ix.index).fillna(0.0)
                lv = _levels(ix, proj, cuts)
                meta.append({"drop": drop, "component": dc, "trend_weight": tw})
                rows.append(lv.astype(str).rename(len(rows)))
                rk = proj.where(ix["eti_eligible"] & ~ix["is_saturated"]).rank(ascending=False, method="min")
                ranks.append(rk.rename(len(ranks)))
                if drop is None and dc is None:
                    sens.append({"trend_weight": tw, "at_risk": sorted(lv.index[lv.isin(AT_RISK)])})
    scen = pd.concat(rows, axis=1)
    meta = pd.DataFrame(meta)
    same = scen.eq(outlook.astype(str), axis=0)
    agree = same.mean(axis=1)
    fam = {"agree_months": meta["component"].isna() & (meta["trend_weight"] == trend_weight),
           "agree_components": meta["drop"].isna() & (meta["trend_weight"] == trend_weight),
           "agree_trend": meta["drop"].isna() & meta["component"].isna()}
    families = pd.concat([same.loc[:, m.to_numpy()].mean(axis=1).rename(k) for k, m in fam.items()], axis=1)
    rk = pd.concat(ranks, axis=1)

    contrib = contributions(comp, base_w)
    contrib["c_trend"] = (trend_weight * delta.reindex(idx.index)).fillna(0.0)
    table = pd.concat([
        idx[["eti", "eti_eligible", "is_saturated", "eti_emerging_rank"]],
        idx1["eti"].rename("eti_h1"), idx2["eti"].rename("eti_h2"), delta, direc,
        projected.rename("projected"),
        projected.where(idx["eti_eligible"] & ~idx["is_saturated"]).rank(ascending=False, method="min").rename("outlook_rank"),
        now.astype(str).rename("risk_level_now"), outlook.astype(str).rename("outlook_level"),
        drivers_text(contrib), contrib,
        agree.rename("level_agreement"), families,
        rk.quantile(0.1, axis=1).rename("rank_p10"), rk.quantile(0.9, axis=1).rename("rank_p90"),
    ], axis=1)
    table["confidence"] = np.where(table["level_agreement"] >= CONF_HIGH, "High",
                                   np.where(table["level_agreement"] >= CONF_MED, "Medium", "Low"))
    table.loc[table["outlook_level"] == RM.NOT_RATED, ["confidence", "direction"]] = ["n/a", "Unknown"]
    table["at_risk"] = table["outlook_level"].isin(AT_RISK)
    table.index.name = "neighbourhood_code"

    base = set(sens[[s["trend_weight"] for s in sens].index(trend_weight)]["at_risk"])
    ts = pd.DataFrame([{"trend_weight": s["trend_weight"], "n_at_risk": len(s["at_risk"]),
                        "left_vs_default": sorted(base - set(s["at_risk"])),
                        "joined_vs_default": sorted(set(s["at_risk"]) - base)} for s in sens]).sort_values("trend_weight")
    outside = [c for c in table.index[table["at_risk"]] if c not in E.CIUTAT_VELLA]
    robust = [c for c in outside if table.loc[c, "confidence"] in ("High", "Medium")]
    objectives = {"objective_1_at_risk_outside_ciutat_vella": outside,
                  "objective_1_met": len(outside) >= 5,
                  # the count above is ~25% of the rated barris by construction (rank-based cut); this one is the
                  # stronger statement: flagged AND not flipping to another level under the scenarios
                  "objective_1_robust_outside_ciutat_vella": robust,
                  "objective_1_robust_met": len(robust) >= 5,
                  "objective_4_coverage": E.coverage(idx),
                  "n_at_risk": int(table["at_risk"].sum()),
                  "n_at_risk_low_confidence": int((table["at_risk"] & (table["confidence"] == "Low")).sum()),
                  "n_scenarios": int(scen.shape[1])}
    return {"table": table, "index": idx, "persistence": persistence(idx1, idx2), "dead_band": dead,
            "trend_sensitivity": ts, "scenario_levels": scen, "objectives": objectives,
            "settings": {"trend_weight": trend_weight, "dead_band_factor": band, "cuts": cuts}}
