"""RADAR-BCN | WBS 1.4.4 | Spillover indicator | v0.1 (draft)

Owner: Arnau Arevalo.  Feeds the composite index (WBS 1.4.6) and the clusters (1.4.9).

Idea
----
A neighbourhood is "emerging" when visitor pressure that used to concentrate in already
saturated areas starts to arrive in it.  For every destination neighbourhood j and month m:

    spill_trips(j,m)   = trips arriving in j from the saturated set S   (origin in S, origin != j)
    inbound_trips(j,m) = all trips arriving in j
    spill_share(j,m)   = spill_trips / inbound_trips
    spill_per_1k(j,m)  = spill_trips / resident_population(j) * 1000

Growth is always measured for the SAME month one year earlier (removes seasonality, as the
Charter prescribes) and relative to the city:

    share_yoy_pp(j,m)   = (spill_share(j,m) - spill_share(j,m-12)) * 100
    rel_to_city_pp(j,m) = share_yoy_pp(j,m) - same quantity for all non-saturated areas pooled

The indicator that goes into the composite index is `spillover_z`: the robust z-score
(median/MAD, centred on *eligible* neighbourhoods) of the window-average `rel_to_city_pp`.
It is computed for every neighbourhood with data; saturated, tiny-population or heavily
censored areas carry `eligible=False` and are left out of the RANK only.

Data rules respected (Work Plan sec. 1.3): trips within the same neighbourhood are excluded;
flows < 15 trips are published as 0 (censored, so we report how much of each destination is
censored instead of treating zeros as real zeros); unique visitors are never summed here
(only trip counts are).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CENSOR_THRESHOLD = 15            # flows below this are published as 0
DEFAULT_MIN_POP = 5_000          # risk R9: tiny populations inflate per-resident ratios
VALID_CODES = [f"{i:02d}" for i in range(1, 74)]   # official barri numbering, 73 areas


@dataclass(frozen=True)
class Schema:
    """Column names of a generic daily/monthly origin-destination table (used for the synthetic data).

    The real Telefonica M1 file does NOT go through here: `aggregate_mobility.py` streams it to a monthly table
    and `telefonica_io.load_monthly_aggregate` loads that (visitor segments only by default).
    """
    date: str = "date"
    origin: str = "origin_code"
    dest: str = "dest_code"
    trips: str = "trips"


# --------------------------------------------------------------------------- loading
def load_population(path) -> pd.DataFrame:
    """Open Data BCN padro file -> [neighbourhood_code, neighbourhood_name, year, resident_population]."""
    df = pd.read_csv(path, dtype={"neighbourhood_code": str}, encoding="utf-8-sig")
    df["year"] = pd.to_datetime(df["reference_date"]).dt.year
    return df[["neighbourhood_code", "neighbourhood_name", "year", "resident_population"]]


def standardise_flows(df: pd.DataFrame, schema: Schema = Schema(), code_map: Optional[dict] = None,
                      date_format: Optional[str] = None) -> pd.DataFrame:
    """Rename columns, standardise neighbourhood codes, drop intra-neighbourhood rows.

    code_map: {raw 8/9-digit code -> '01'..'73'} (the code-matching table of WBS 1.3.1).
    Without a map, 1-2 digit codes are just zero-padded.
    """
    out = df.rename(columns={schema.date: "date", schema.origin: "origin",
                             schema.dest: "dest", schema.trips: "trips"})[["date", "origin", "dest", "trips"]].copy()
    for c in ("origin", "dest"):
        out[c] = out[c].astype(str).str.strip()
        if code_map is not None:
            out[c] = out[c].map(lambda x: code_map.get(x, x))
        else:
            short = out[c].str.fullmatch(r"\d{1,2}")
            out.loc[short, c] = out.loc[short, c].str.zfill(2)
    out["date"] = pd.to_datetime(out["date"], format=date_format)
    out["trips"] = pd.to_numeric(out["trips"], errors="coerce").fillna(0)   # NA == censored == 0
    return out[out["origin"] != out["dest"]].reset_index(drop=True)


def monthly_flows(flows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to [month, origin, dest, trips]. Works for daily or monthly input."""
    f = flows.copy()
    f["month"] = f["date"].dt.to_period("M").dt.to_timestamp()
    return f.groupby(["month", "origin", "dest"], as_index=False)["trips"].sum()


def _pop_for(df: pd.DataFrame, pop: pd.DataFrame, code_col: str, date_col: str = "month") -> pd.DataFrame:
    """Attach resident population by the latest population year <= the row's year."""
    p = pop.rename(columns={"neighbourhood_code": code_col, "resident_population": "population"})
    p = p[[code_col, "year", "population"]].assign(year=lambda x: x["year"].astype("int64")).sort_values("year")
    d = df.copy()
    d["year"] = d[date_col].dt.year.astype("int64")
    d = pd.merge_asof(d.sort_values("year"), p, on="year", by=code_col, direction="backward")
    return d.sort_values([date_col, code_col]).reset_index(drop=True)


# --------------------------------------------------------------------------- saturated set
def pick_saturated(flows_m: pd.DataFrame, pop: pd.DataFrame, reference_months: Iterable,
                   k: int = 10, visitor_pressure: Optional[pd.DataFrame] = None,
                   min_pop: int = DEFAULT_MIN_POP, exclude: Iterable[str] = ()) -> list[str]:
    """Top-k neighbourhoods by visitor pressure over `reference_months` ("already saturated").

    Only months in `reference_months` are used, so a validation run can pass 2023-2024 and
    never see 2025 (no look-ahead).  `visitor_pressure` is the WBS 1.4.1 table
    [neighbourhood_code, month, visitor_pressure]; until it exists the provisional proxy is
    inbound trips per resident (mobility).  Neighbourhoods under `min_pop` residents are never
    picked (risk R9).
    """
    ref = pd.DatetimeIndex(reference_months)
    if visitor_pressure is None:
        inb = flows_m[flows_m["month"].isin(ref)].groupby(["month", "dest"], as_index=False)["trips"].sum()
        inb = _pop_for(inb, pop, "dest")
        inb["vp"] = inb["trips"] / inb["population"]
        score = inb.groupby("dest")["vp"].mean()
        popn = inb.groupby("dest")["population"].mean()
    else:
        vp = visitor_pressure[visitor_pressure["month"].isin(ref)]
        score = vp.groupby("neighbourhood_code")["visitor_pressure"].mean()
        popn = pop[pop["year"].isin(ref.year)].groupby("neighbourhood_code")["resident_population"].mean()
    ok = score.index.isin(VALID_CODES) & ~score.index.isin(list(exclude)) \
        & (popn.reindex(score.index).fillna(0).to_numpy() >= min_pop)
    return list(score[ok].nlargest(k).index)


# --------------------------------------------------------------------------- indicator
def spillover_table(flows_m: pd.DataFrame, pop: pd.DataFrame, saturated: Iterable[str],
                    min_pop: int = DEFAULT_MIN_POP, n_origins: int = len(VALID_CODES)) -> pd.DataFrame:
    """One row per (month, dest) with spill trips, shares and data-quality flags."""
    sat = set(saturated)
    f = flows_m
    f_nz = f.assign(nz=(f["trips"] > 0).astype(int))
    inbound = f_nz.groupby(["month", "dest"]).agg(inbound_trips=("trips", "sum"),
                                                   n_origins_reported=("nz", "sum"))
    spill = (f[f["origin"].isin(sat) & (f["origin"] != f["dest"])]
             .groupby(["month", "dest"])["trips"].sum().rename("spill_trips"))
    t = inbound.join(spill).fillna({"spill_trips": 0}).reset_index()
    t = _pop_for(t, pop, "dest")
    t["spill_share"] = np.where(t["inbound_trips"] > 0, t["spill_trips"] / t["inbound_trips"], np.nan)
    t["spill_per_1k"] = t["spill_trips"] / t["population"] * 1000
    # share of possible origin->dest pairs with no reported flow (zero or missing): censoring exposure
    t["censoring_rate"] = (1 - t["n_origins_reported"] / (n_origins - 1)).clip(0, 1)
    t["is_saturated"] = t["dest"].isin(sat)
    t["low_pop"] = t["population"] < min_pop
    return t


def add_yoy(t: pd.DataFrame) -> pd.DataFrame:
    """Year-on-year change for the same month, absolute and relative to the city."""
    t = t.copy()
    prev = t[["month", "dest", "spill_share", "spill_per_1k"]].rename(
        columns={"spill_share": "spill_share_prev", "spill_per_1k": "spill_per_1k_prev"})
    prev["month"] = prev["month"] + pd.DateOffset(years=1)
    t = t.merge(prev, on=["month", "dest"], how="left")
    t["share_yoy_pp"] = (t["spill_share"] - t["spill_share_prev"]) * 100

    ns = t[~t["is_saturated"]]
    city = ns.groupby("month").agg(spill=("spill_trips", "sum"), inb=("inbound_trips", "sum"))
    city["city_share"] = city["spill"] / city["inb"]
    city_prev = city["city_share"].copy()
    city_prev.index = city_prev.index + pd.DateOffset(years=1)
    city["city_share_yoy_pp"] = (city["city_share"] - city_prev.reindex(city.index)) * 100
    t = t.merge(city[["city_share_yoy_pp"]], left_on="month", right_index=True, how="left")

    t["rel_to_city_pp"] = t["share_yoy_pp"] - t["city_share_yoy_pp"]
    t["per1k_yoy_pct"] = np.where(t["spill_per_1k_prev"] > 0,
                                  (t["spill_per_1k"] / t["spill_per_1k_prev"] - 1) * 100, np.nan)
    return t


def summarise(t: pd.DataFrame, window_months: Iterable, max_censoring: float = 0.5,
              min_months: int = 4) -> pd.DataFrame:
    """Per-neighbourhood indicator over a window of months (e.g. Jan-Aug 2024 vs Jan-Aug 2023).

    Output index = neighbourhood_code. `spillover_z` is NaN for non-eligible areas
    (saturated, under min population, too censored, or too few valid months).
    """
    w = t[t["month"].isin(pd.DatetimeIndex(window_months))]
    g = w.groupby("dest").agg(
        rel_to_city_pp=("rel_to_city_pp", "mean"),
        share_yoy_pp=("share_yoy_pp", "mean"),
        per1k_yoy_pct=("per1k_yoy_pct", "median"),
        spill_share=("spill_share", "mean"),
        spill_per_1k=("spill_per_1k", "mean"),
        censoring_rate=("censoring_rate", "mean"),
        n_months=("rel_to_city_pp", "count"),
        is_saturated=("is_saturated", "max"),
        low_pop=("low_pop", "max"),
    )
    g["eligible"] = (~g["is_saturated"].astype(bool) & ~g["low_pop"].astype(bool)
                     & (g["censoring_rate"] <= max_censoring) & (g["n_months"] >= min_months))
    # The z-score is centred/scaled on ELIGIBLE areas only, but computed for every area that has data,
    # so the composite index can still cover >=95% of neighbourhoods (Charter objective 4).
    # Only the RANK is restricted to eligible areas; check `eligible` before reading a value.
    x = g.loc[g["eligible"], "rel_to_city_pp"]
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    g["spillover_z"] = (g["rel_to_city_pp"] - med) / mad if mad and mad > 0 else np.nan
    g["spillover_rank"] = g["spillover_z"].where(g["eligible"]).rank(ascending=False, method="min")
    g.index.name = "neighbourhood_code"
    return g.sort_values(["eligible", "spillover_z"], ascending=[False, False])


# --------------------------------------------------------------------------- diagnostics
def proxy_target_growth(flows_m: pd.DataFrame, pop: pd.DataFrame, window_months: Iterable) -> pd.Series:
    """PROVISIONAL realised-growth proxy: inbound trips per resident, same months, YoY (%).

    Replace with the real visitor-pressure growth from WBS 1.4.1/1.4.2 (unique visitors per
    resident) as soon as it exists; the formal comparison with the baseline is WBS 1.4.7.
    """
    win = pd.DatetimeIndex(window_months)
    inb = flows_m.groupby(["month", "dest"], as_index=False)["trips"].sum()
    inb = _pop_for(inb, pop, "dest")
    inb["pressure"] = inb["trips"] / inb["population"]
    cur = inb[inb["month"].isin(win)].groupby("dest")["pressure"].mean()
    prv = inb[inb["month"].isin(win - pd.DateOffset(years=1))].groupby("dest")["pressure"].mean()
    out = (cur / prv - 1) * 100
    out.index.name = "neighbourhood_code"
    return out.rename("target_growth_pct")


def signal_check(summary: pd.DataFrame, target: pd.Series, k: int = 10) -> dict:
    """Does the indicator computed on the training window rank the later growth? (diagnostic only)"""
    d = summary[summary["eligible"]][["spillover_z"]].join(target.rename("target"), how="inner").dropna()
    rho, p = spearmanr(d["spillover_z"], d["target"])
    top_ind = set(d.nlargest(k, "spillover_z").index)
    top_real = set(d.nlargest(k, "target").index)
    return {"n": len(d), "spearman": float(rho), "p_value": float(p),
            "topk_hits": len(top_ind & top_real), "k": k,
            "topk_hits_expected_by_chance": round(k * k / len(d), 2)}
