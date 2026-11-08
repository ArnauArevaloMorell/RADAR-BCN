"""RADAR-BCN | WBS 1.4.1 - 1.4.3 | Visitor pressure, growth and visitor mix from the tourism table (T4, T1).

Definitions (Work Plan v0.3):
  1.4.1 visitor pressure : monthly unique visitors per resident, per barrio
  1.4.2 growth           : year-on-year growth of that pressure for the SAME months, relative to the city as a whole
  1.4.3 visitor mix      : change in visitor origin (international share) and in tourists vs day-trippers
                           (tourist share), same months a year earlier, relative to the city

Choices made here (team decisions are flagged in the README, not hidden):
* Pressure is averaged over the window months; it is never summed over months, days or barrios (rule Rq10).
* Growth is a log ratio, ln(pressure_m / pressure_{m-12}): symmetric, no blow-up for small bases.  The city benchmark
  is the T1 municipality series (a true unique count).  Without T1 the benchmark falls back to the median barrio and
  the output says so in `benchmark`.
* A barrio-month with suppressed (NA) segments is only a lower bound.  A comparison month-vs-month-a-year-earlier is
  used only when BOTH months have at least `min_completeness` of the 5 possible segments (default 3 of 5).
* Every indicator is a robust z-score (median/MAD) centred on the ELIGIBLE barris and computed for every barri with
  data, so the composite can cover >= 95% of them (Charter objective 4); `eligible` says who is ranked.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

import tourism as TM
from spillover import DEFAULT_MIN_POP, _pop_for

MIN_COMPLETENESS = 0.6
MIN_MONTHS = 4


def robust_z(x: pd.Series, ref: Optional[pd.Series] = None) -> pd.Series:
    """(x - median) / (1.4826 * MAD), with median/MAD taken over `ref` (bool mask, default all)."""
    base = x if ref is None else x[ref.reindex(x.index, fill_value=False)]
    base = base.dropna()
    if base.empty:
        return pd.Series(np.nan, index=x.index)
    med = base.median()
    mad = (base - med).abs().median() * 1.4826
    return (x - med) / mad if mad and mad > 0 else pd.Series(np.nan, index=x.index)


def city_population(pop: pd.DataFrame, months: Iterable) -> pd.Series:
    """Total residents of the 73 barris for each month (latest register year <= the month's year)."""
    tot = pop.groupby("year")["resident_population"].sum().sort_index()
    years = pd.DatetimeIndex(months).year
    return pd.Series([tot[tot.index <= y].iloc[-1] if (tot.index <= y).any() else np.nan for y in years],
                     index=pd.DatetimeIndex(months), dtype=float)


# --------------------------------------------------------------------------- 1.4.1 visitor pressure
def visitor_pressure_table(tv_barrio: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    """[month, barrio, visitors, intl, tourist, completeness, population, visitor_pressure]."""
    t = TM.segment_totals(tv_barrio, by="barrio")
    t = _pop_for(t, pop, "barrio")
    t["visitor_pressure"] = t["visitors"] / t["population"]
    return t


def city_pressure_table(tv_city: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    """[month, visitors, intl, tourist, completeness, population, visitor_pressure] for the whole city (from T1)."""
    t = TM.segment_totals(tv_city, by="city")
    t["population"] = t["month"].map(city_population(pop, t["month"]))
    t["visitor_pressure"] = t["visitors"] / t["population"]
    return t


def pressure_for_saturation(vp: pd.DataFrame) -> pd.DataFrame:
    """Shape expected by spillover.pick_saturated(visitor_pressure=...)."""
    return vp[["barrio", "month", "visitor_pressure"]].rename(columns={"barrio": "neighbourhood_code"})


# --------------------------------------------------------------------------- 1.4.2 / 1.4.3 year-on-year
def _prev_year(t: pd.DataFrame, cols: list, key: list) -> pd.DataFrame:
    p = t[key + cols].copy()
    p["month"] = p["month"] + pd.DateOffset(years=1)
    return p.rename(columns={c: f"{c}_prev" for c in cols})


def yoy_table(vp: pd.DataFrame, city: Optional[pd.DataFrame], min_completeness: float = MIN_COMPLETENESS) -> pd.DataFrame:
    """Per (month, barrio): growth and mix changes vs the same month a year earlier, relative to the city."""
    cols = ["visitor_pressure", "visitors", "intl", "tourist", "completeness"]
    t = vp.merge(_prev_year(vp, cols, ["barrio", "month"]), on=["barrio", "month"], how="left")
    valid = (t["completeness"] >= min_completeness) & (t["completeness_prev"] >= min_completeness)
    pos = (t["visitor_pressure"] > 0) & (t["visitor_pressure_prev"] > 0)
    t["growth_log"] = np.where(valid & pos, np.log(t["visitor_pressure"] / t["visitor_pressure_prev"]), np.nan)
    ok = valid & (t["visitors"] > 0) & (t["visitors_prev"] > 0)
    t["intl_share"] = np.where(ok, t["intl"] / t["visitors"], np.nan)
    t["tourist_share"] = np.where(ok, t["tourist"] / t["visitors"], np.nan)
    t["d_intl_pp"] = np.where(ok, (t["intl"] / t["visitors"] - t["intl_prev"] / t["visitors_prev"]) * 100, np.nan)
    t["d_tourist_pp"] = np.where(ok, (t["tourist"] / t["visitors"] - t["tourist_prev"] / t["visitors_prev"]) * 100, np.nan)

    if city is not None:
        c = city.merge(_prev_year(city, cols, ["month"]), on="month", how="left")
        c["c_growth_log"] = np.log(c["visitor_pressure"] / c["visitor_pressure_prev"])
        c["c_d_intl_pp"] = (c["intl"] / c["visitors"] - c["intl_prev"] / c["visitors_prev"]) * 100
        c["c_d_tourist_pp"] = (c["tourist"] / c["visitors"] - c["tourist_prev"] / c["visitors_prev"]) * 100
        t = t.merge(c[["month", "c_growth_log", "c_d_intl_pp", "c_d_tourist_pp"]], on="month", how="left")
        t["benchmark"] = "T1"
    else:
        med = t.groupby("month")[["growth_log", "d_intl_pp", "d_tourist_pp"]].transform("median")
        t["c_growth_log"], t["c_d_intl_pp"], t["c_d_tourist_pp"] = med["growth_log"], med["d_intl_pp"], med["d_tourist_pp"]
        t["benchmark"] = "median barrio"
    t["growth_rel_log"] = t["growth_log"] - t["c_growth_log"]
    t["d_intl_rel_pp"] = t["d_intl_pp"] - t["c_d_intl_pp"]
    t["d_tourist_rel_pp"] = t["d_tourist_pp"] - t["c_d_tourist_pp"]
    return t


def build_indicators(vp: pd.DataFrame, city: Optional[pd.DataFrame], window_months: Iterable,
                     min_pop: int = DEFAULT_MIN_POP, min_completeness: float = MIN_COMPLETENESS,
                     min_months: int = MIN_MONTHS) -> pd.DataFrame:
    """One row per barri: pressure, growth and mix over `window_months` (e.g. Jan-Dec 2024 vs 2023)."""
    win = pd.DatetimeIndex(window_months)
    y = yoy_table(vp, city, min_completeness)
    w = y[y["month"].isin(win)]
    g = w.groupby("barrio").agg(
        visitor_pressure=("visitor_pressure", "mean"),
        growth_rel_log=("growth_rel_log", "mean"),
        growth_log=("growth_log", "mean"),
        d_intl_rel_pp=("d_intl_rel_pp", "mean"),
        d_tourist_rel_pp=("d_tourist_rel_pp", "mean"),
        n_months_growth=("growth_rel_log", "count"),
        n_months_mix=("d_intl_rel_pp", "count"),
        completeness=("completeness", "mean"),
        population=("population", "mean"),
        benchmark=("benchmark", "first"),
    )
    g["growth_pct"] = (np.exp(g["growth_log"]) - 1) * 100
    g["eligible_visitors"] = ((g["population"] >= min_pop) & (g["n_months_growth"] >= min_months)
                              & (g["completeness"] >= min_completeness))
    ref = g["eligible_visitors"]
    g["pressure_z"] = robust_z(np.log(g["visitor_pressure"].where(g["visitor_pressure"] > 0)), ref)
    g["growth_z"] = robust_z(g["growth_rel_log"], ref)
    z_i = robust_z(g["d_intl_rel_pp"], ref)
    z_t = robust_z(g["d_tourist_rel_pp"], ref)
    g["mix_intl_z"], g["mix_tourist_z"] = z_i, z_t
    g["mix_z"] = pd.concat([z_i, z_t], axis=1).mean(axis=1, skipna=False)       # both parts or nothing
    g.index.name = "neighbourhood_code"
    return g
