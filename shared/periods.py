"""RADAR-BCN | New approach after the Iteration 3 mentor session: critical periods instead of half-years.

Why: the 2023-2024 weight check and the 2025 validation showed that half-year averages over all barris blur the
signal (years look alike because summer grows and other months compensate). The mentors asked to
  * catalogue the data (classify days and periods before analysing),
  * look at shorter periods (months, weeks, days) and at the critical ones: Christmas, Easter, summer, events,
  * compare periods within the same year (e.g. Christmas vs an ordinary day), not only year against year.

This module works on DAILY data:
  T5  unique visitors per barri and day (origin x tourist/day-tripper)      -> tourism.load_barrio_day
  T2  unique visitors in the city per day                                    -> tourism.load_city_day
  M1  daily barri-to-barri trips by visitor segment (optional, for flows)   -> data_prep/aggregate_mobility_daily.py

and produces, for each barri:
  1. a day catalogue (weekday / weekend / holiday / critical period / event) shared by every analysis
  2. window statistics: visitors per resident in each critical window and its UPLIFT over weekday-matched
     ordinary days around it (within-year contrast, removes the barri's size and its normal level)
  3. cross-year change of each window (Easter 2024 vs Easter 2023, ...), relative to the city
  4. a barri catalogue: what drives each barri's peaks (summer, Christmas, Easter, a specific event, weekends)
  5. weekly pressure profiles (heatmap)
  6. a signal check: does growth in critical windows 2023->2024 anticipate growth in the same windows 2024->2025,
     better than the current peak pressure and than the old half-year growth? (k hits vs chance)
  7. (with daily mobility) where the extra trips come from during each window
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

from shared import barris as sp

MIN_POP = sp.DEFAULT_MIN_POP
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
KEY_LABELS = {"christmas": "Christmas", "easter": "Easter", "summer": "Summer (Jul-Aug)", "mwc": "Mobile World Congress",
              "primavera": "Primavera Sound", "sonar": "Sónar", "sant_joan": "Sant Joan", "festa_gracia": "Festa de Gràcia",
              "merce": "La Mercè", "weekend": "Weekends"}

DEFAULT_CONFIG = {
    "calendar": "data/public/calendar_bcn_2023_2025.csv",
    "ref_days": 35,
    "min_window_coverage": 0.8,
    "saturated": {"method": "top_k_pressure", "k": 10, "list": []},
    "mobility_segments": ["Internacional", "Nacional", "Regional"],
    "signal_check": {"predictor_keys": ["easter", "summer"], "outcome_keys": ["easter", "summer"],
                     "predictor_year": 2024, "outcome_year": 2025, "k": 10, "hit_quantile": 0.75},
    "catalogue_z": 2.0,
    "visitors": "all",
    "min_ref_daily_trips": 100,
    "paths": {"population": "data/public/Padro_population_by_neighbourhood_2023_2025.csv",
              "tourism_zip": "data/telefonica/output_limite_legal_turismo_v2.zip",
              "codemap": "data/telefonica/mobility_monthly_od_codemap.csv",
              "mobility_daily": "data/telefonica/mobility_daily_od.csv.gz"},
}


def load_config(path=None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path and Path(path).exists():
        over = json.loads(Path(path).read_text(encoding="utf-8"))
        for k, v in over.items():
            if k.startswith("_"):
                continue
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


VISITOR_FILTERS = {
    "all": None,                                                         # every non-resident present (old definition)
    "no_regional": [("Internacional", "Turista"), ("Internacional", "Excursionista"),
                    ("Nacional", "Turista"), ("Nacional", "Excursionista")],
    "international": [("Internacional", "Turista"), ("Internacional", "Excursionista")],
    "overnight": [("Internacional", "Turista"), ("Nacional", "Turista")],
}


def filter_visitors(td: pd.DataFrame, which: str) -> pd.DataFrame:
    """Keep only some visitor segments. 'Regional' visitors are day-trippers from the rest of Catalonia: many are
    commuters, so they fall in holidays and summer and can hide the tourist signal."""
    if which not in VISITOR_FILTERS:
        raise ValueError(f"visitors must be one of {list(VISITOR_FILTERS)}")
    keep = VISITOR_FILTERS[which]
    if keep is None:
        return td
    k = pd.MultiIndex.from_frame(td[["origen", "tipo"]])
    return td[k.isin(keep)].reset_index(drop=True)


# =========================================================================== 1. calendar and day catalogue
def load_calendar(path) -> pd.DataFrame:
    cal = pd.read_csv(path, dtype=str, keep_default_na=False)
    cal["start"] = pd.to_datetime(cal["start"])
    cal["end"] = pd.to_datetime(cal["end"])
    if (cal["end"] < cal["start"]).any():
        raise ValueError("calendar: an entry ends before it starts")
    cal["year"] = cal["end"].dt.year              # Christmas 2023/24 -> 2024 (the January it ends in)
    cal["scope"] = cal["scope"].replace("", "city")
    return cal


def windows(cal: pd.DataFrame) -> pd.DataFrame:
    """Critical windows (periods and events), one row per instance."""
    w = cal[cal["kind"].isin(["period", "event"])].copy()
    w["window"] = w["key"] + "_" + w["year"].astype(str)
    return w.reset_index(drop=True)


def day_catalogue(days: pd.DatetimeIndex, cal: pd.DataFrame) -> pd.DataFrame:
    """One row per day: weekday, holiday, the periods and events it belongs to, and a single day type."""
    d = pd.DataFrame({"day": pd.DatetimeIndex(days).normalize()}).drop_duplicates().sort_values("day")
    d["weekday"] = d["day"].dt.dayofweek
    d["weekday_name"] = d["weekday"].map(dict(enumerate(WEEKDAYS)))
    d["is_weekend"] = d["weekday"] >= 5
    d["year"] = d["day"].dt.year
    d["month"] = d["day"].dt.month
    d["iso_week"] = d["day"].dt.strftime("%G-W%V")
    d["season"] = d["month"].map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                  6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    for col, kinds in (("holiday", ["holiday"]), ("period", ["period"]), ("event", ["event"])):
        lab = pd.Series("", index=d.index)
        for _, r in cal[cal["kind"].isin(kinds)].iterrows():
            m = d["day"].between(r["start"], r["end"])
            lab[m] = np.where(lab[m] == "", r["key"], lab[m] + "," + r["key"])
        d[col] = lab
    d["day_type"] = np.select(
        [d["holiday"] != "", d["period"] != "", d["event"] != "", d["is_weekend"]],
        ["holiday", "critical period", "event", "ordinary weekend"], "ordinary weekday")
    d["ordinary"] = d["day_type"].str.startswith("ordinary")
    return d.reset_index(drop=True)


# =========================================================================== daily panels
def _pop_lookup(pop: pd.DataFrame) -> pd.DataFrame:
    return pop.pivot_table(index="neighbourhood_code", columns="year", values="resident_population")


def attach_population(df: pd.DataFrame, pop: pd.DataFrame, unit: str = "barrio") -> pd.Series:
    """Residents of the latest register year <= the day's year (as the monthly pipeline does)."""
    pt = _pop_lookup(pop)
    years = np.array(sorted(pt.columns))
    yr = df["day"].dt.year.to_numpy()
    use = years[np.clip(np.searchsorted(years, yr, side="right") - 1, 0, len(years) - 1)]
    if unit == "city":
        tot = pt.sum(axis=0)
        return pd.Series(tot.reindex(use).to_numpy(), index=df.index)
    stacked = pt.stack()
    idx = pd.MultiIndex.from_arrays([df[unit].to_numpy(), use])
    return pd.Series(stacked.reindex(idx).to_numpy(), index=df.index)


def daily_panel(td_barri: pd.DataFrame, td_city: Optional[pd.DataFrame], pop: pd.DataFrame) -> tuple:
    """(barri panel, city panel): visitors, intl, tourist per resident, per day."""
    from shared import tourism as TM
    b = TM.day_totals(td_barri, by="barrio")
    b["population"] = attach_population(b, pop, "barrio")
    b["pressure"] = b["visitors"] / b["population"]
    b["intl_pressure"] = b["intl"] / b["population"]
    b["intl_share"] = b["intl"] / b["visitors"].where(b["visitors"] > 0)
    c = None
    if td_city is not None and len(td_city):
        c = TM.day_totals(td_city, by="city")
        c["population"] = attach_population(c, pop, "city")
        c["pressure"] = c["visitors"] / c["population"]
        c["intl_pressure"] = c["intl"] / c["population"]
        c["intl_share"] = c["intl"] / c["visitors"].where(c["visitors"] > 0)
        c["barrio"] = "city"
    return b, c


# =========================================================================== 2. window statistics
def _ref_days(cat: pd.DataFrame, start, end, ref_days: int) -> pd.DataFrame:
    lo, hi = start - pd.Timedelta(days=ref_days), end + pd.Timedelta(days=ref_days)
    return cat[cat["ordinary"] & cat["day"].between(lo, hi) & ~cat["day"].between(start, end)]


def window_stats(panel: pd.DataFrame, cat: pd.DataFrame, wins: pd.DataFrame, value: str = "pressure",
                 unit: str = "barrio", ref_days: int = 35, min_coverage: float = 0.8) -> pd.DataFrame:
    """Per unit and window: mean `value` in the window, weekday-matched mean over ordinary days around it,
    log uplift, and how many days of each were available."""
    out = []
    wd = cat.set_index("day")["weekday"]
    pv = panel[["day", unit, value]].dropna()
    pv = pv.assign(weekday=pv["day"].map(wd))
    for _, w in wins.iterrows():
        wdays = cat[cat["day"].between(w["start"], w["end"])]
        n_cal = (w["end"] - w["start"]).days + 1
        if len(wdays) < min_coverage * n_cal:
            continue                                   # window outside the data range
        rdays = _ref_days(cat, w["start"], w["end"], ref_days)
        inw = pv[pv["day"].isin(wdays["day"])]
        inr = pv[pv["day"].isin(rdays["day"])]
        if inw.empty or inr.empty:
            continue
        lvl = inw.groupby(unit)[value].mean()
        n_w = inw.groupby(unit).size()
        wcount = wdays["weekday"].value_counts()
        rmean = inr.groupby([unit, "weekday"])[value].mean().unstack()
        weights = wcount.reindex(rmean.columns).fillna(0)
        have = rmean.notna()
        ref = (rmean.fillna(0) * weights).sum(axis=1) / (have * weights).sum(axis=1).replace(0, np.nan)
        ref = ref.fillna(inr.groupby(unit)[value].mean())
        df = pd.DataFrame({"level": lvl, "ref": ref.reindex(lvl.index), "n_days": n_w,
                           "n_ref_days": inr.groupby(unit).size().reindex(lvl.index)})
        df["coverage"] = df["n_days"] / n_cal
        df = df[df["coverage"] >= min_coverage]
        df["uplift"] = np.log(df["level"] / df["ref"])
        df["key"], df["year"], df["window"] = w["key"], int(w["year"]), w["window"]
        df["scope"] = w["scope"]
        out.append(df.reset_index().rename(columns={unit: "unit"}))
    if not out:
        return pd.DataFrame(columns=["unit", "level", "ref", "n_days", "n_ref_days", "coverage", "uplift",
                                     "key", "year", "window", "scope"])
    return pd.concat(out, ignore_index=True)


def relative_to_city(ws_b: pd.DataFrame, ws_c: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Add rel_uplift = barri uplift - city uplift for the same window."""
    out = ws_b.copy()
    if ws_c is None or ws_c.empty:
        out["rel_uplift"] = out["uplift"] - out.groupby("window")["uplift"].transform("median")
        out["city_level"] = np.nan
        return out
    c = ws_c.set_index("window")
    out["city_uplift"] = out["window"].map(c["uplift"])
    out["city_level"] = out["window"].map(c["level"])
    out["rel_uplift"] = out["uplift"] - out["city_uplift"]
    return out


# =========================================================================== 3. cross-year change


# =========================================================================== 4. barri catalogue
def robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    return (s - med) / (mad if mad and np.isfinite(mad) else (s.std() or 1.0))


# =========================================================================== 5. weekly profiles


# =========================================================================== 6. signal check
def signal_check(cy: pd.DataFrame, ws: pd.DataFrame, annual: pd.DataFrame, eligible: list, sc: dict) -> dict:
    """Predictor: mean relative change of the predictor windows (year Y vs Y-1). Outcome: same for the outcome
    windows one year later. Compared with two baselines: the barri's level in those windows in year Y (current
    peak pressure) and the old half-year view (Jan-Aug growth Y vs Y-1). Hits = barris in the top quantile of the
    outcome; reported with chance and the hypergeometric p-value."""
    py, oy, k, q = sc["predictor_year"], sc["outcome_year"], int(sc["k"]), float(sc["hit_quantile"])
    pred = (cy[(cy["year"] == py) & cy["key"].isin(sc["predictor_keys"])]
            .groupby("unit")["d_level_rel"].mean())
    outc = (cy[(cy["year"] == oy) & cy["key"].isin(sc["outcome_keys"])]
            .groupby("unit")["d_level_rel"].mean())
    lvl = (ws[(ws["year"] == py) & ws["key"].isin(sc["predictor_keys"])]
           .assign(ll=lambda d: np.log(d["level"])).groupby("unit")["ll"].mean())
    ann = annual[annual["year"] == py].set_index("unit")["d_level_rel"]
    u = sorted(set(eligible) & set(pred.dropna().index) & set(outc.dropna().index) & set(lvl.dropna().index))
    if len(u) < 3 * k:
        return {"run": False, "reason": f"only {len(u)} barris have both years of the windows"}
    outc = outc.reindex(u)
    hits = outc >= outc.quantile(q)
    n_hit = int(hits.sum())
    methods = {"critical-window growth (new)": pred.reindex(u), "peak level (baseline)": lvl.reindex(u),
               "Jan-Aug growth (old view)": ann.reindex(u)}
    rows = []
    for name, s in methods.items():
        s = s.dropna()
        top = list(s.nlargest(k).index)
        h = int(hits.reindex(top).sum())
        rows.append({"method": name, "hits": h, "k": k, "precision": h / k,
                     "chance_hits": k * n_hit / len(u),
                     "p_value": float(hypergeom.sf(h - 1, len(u), n_hit, k)),
                     "spearman_vs_outcome": float(spearmanr(s, outc.reindex(s.index))[0]), "top": top})
    return {"run": True, "universe": len(u), "n_hits_possible": n_hit, "table": pd.DataFrame(rows),
            "hits": list(hits[hits].index), "predictor_year": py, "outcome_year": oy,
            "predictor_keys": sc["predictor_keys"], "outcome_keys": sc["outcome_keys"]}


# =========================================================================== 7. flows in critical windows


# =========================================================================== event sanity check
