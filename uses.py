"""RADAR-BCN | Uses beyond 'more resources': who carries the load (a fair share of the tourist tax).

crowded_days   per barri and year: days on which it was at least pct above its average day (geometric mean of its
               ordinary days that year). A day count, not a visitor count.
fund_shares    three ways to share a fund among the rated barris, as % of the fund:
                 extra visitors       its share of the city's visitors above each barri's average day
                 residents x crowded  residents x crowded days (how many people live with the crowds, how often)
                 per resident         residents only (the usual way, blind to tourism)
Only day counts and shares leave this module (risk R10).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import forecast as F


def crowded_days(p: F.Panel, year: int, pct: float, rated) -> pd.DataFrame:
    m = p.days.year == year
    om = m & p.ordinary
    with np.errstate(all="ignore"):
        avg = np.nanmean(p.L[om], axis=0)                        # log average ordinary day of that year
        ratio = np.exp(p.L[m] - avg[None, :])
    crowded = np.nansum(ratio >= 1 + pct / 100, axis=0)
    have = np.sum(np.isfinite(ratio), axis=0)
    pop = p.pop.reindex(p.barris).to_numpy(float)
    excess = pop * np.nansum(np.clip(np.exp(p.L[m]) - np.exp(avg)[None, :], 0, None), axis=0)   # internal only
    d = pd.DataFrame({"barri": p.barris, "crowded_days": crowded.astype(int), "days_with_data": have.astype(int),
                      "_excess": excess, "_pop": pop})
    d = d[d["barri"].isin(set(rated)) & (d["days_with_data"] >= 300)].copy()
    d["crowded_days"] = (d["crowded_days"] * 365 / d["days_with_data"]).round().astype(int)   # per 365 days
    return d.reset_index(drop=True)


def fund_shares(cd: pd.DataFrame) -> pd.DataFrame:
    out = cd[["barri", "crowded_days"]].copy()
    out["extra_visitors_pct"] = 100 * cd["_excess"] / cd["_excess"].sum()
    rc = cd["_pop"] * cd["crowded_days"]
    out["residents_x_crowded_pct"] = 100 * rc / rc.sum()
    out["per_resident_pct"] = 100 * cd["_pop"] / cd["_pop"].sum()
    return out.round(2)
