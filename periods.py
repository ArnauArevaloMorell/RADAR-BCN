"""RADAR-BCN | New approach after the Iteration 3 mentor session: critical periods instead of half-years.

Why: the 2023-2024 weight check and the 2025 validation showed that half-year averages over all barris blur the
signal (years look alike because summer grows and other months compensate). The mentors asked to
  * catalogue the data (classify days and periods before analysing),
  * look at shorter periods (months, weeks, days) and at the critical ones: Christmas, Easter, summer, events,
  * compare periods within the same year (e.g. Christmas vs an ordinary day), not only year against year.

This module works on DAILY data:
  T5  unique visitors per barri and day (origin x tourist/day-tripper)      -> tourism.load_barrio_day
  T2  unique visitors in the city per day                                    -> tourism.load_city_day
  M1  daily barri-to-barri trips by visitor segment (optional, for flows)   -> aggregate_mobility_daily.py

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

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

import spillover as sp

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


def config_hash(cfg: dict) -> str:
    keep = {k: cfg.get(k) for k in ("ref_days", "min_window_coverage", "saturated", "mobility_segments", "signal_check",
                                    "visitors", "min_ref_daily_trips")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]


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
    import tourism as TM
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


def weekend_stats(panel: pd.DataFrame, cat: pd.DataFrame, value="pressure", unit="barrio") -> pd.DataFrame:
    """Per unit and year: log(ordinary weekend / ordinary weekday)."""
    t = panel[["day", unit, value]].dropna().merge(cat[["day", "day_type", "year"]], on="day")
    t = t[t["day_type"].isin(["ordinary weekend", "ordinary weekday"])]
    g = t.groupby([unit, "year", "day_type"])[value].mean().unstack()
    g["uplift"] = np.log(g["ordinary weekend"] / g["ordinary weekday"])
    return g.reset_index().rename(columns={unit: "unit"})[["unit", "year", "uplift"]].assign(key="weekend")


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
def cross_year(ws: pd.DataFrame) -> pd.DataFrame:
    """For each unit and key: change of the window level (log, relative to the city) and of the uplift between
    consecutive years in which the window exists."""
    rows = []
    for (u, k), g in ws.groupby(["unit", "key"]):
        g = g.sort_values("year").set_index("year")
        for y in g.index:
            if y - 1 in g.index:
                a, b = g.loc[y - 1], g.loc[y]
                d_level = np.log(b["level"] / a["level"])
                d_city = (np.log(b["city_level"] / a["city_level"]) if pd.notna(a.get("city_level", np.nan))
                          else np.nan)
                rows.append({"unit": u, "key": k, "year": y, "d_level": d_level, "d_city": d_city,
                             "d_level_rel": d_level - d_city if pd.notna(d_city) else np.nan,
                             "d_uplift": b["uplift"] - a["uplift"]})
    out = pd.DataFrame(rows)
    if len(out) and out["d_level_rel"].isna().all():                    # no city table: centre on the median
        out["d_level_rel"] = out["d_level"] - out.groupby(["key", "year"])["d_level"].transform("median")
    return out


def annual_growth(panel: pd.DataFrame, cat: pd.DataFrame, city: Optional[pd.DataFrame], months=(1, 8)) -> pd.DataFrame:
    """The old view, on the same daily data: mean pressure Jan-Aug of a year vs the year before, relative to city."""
    def mean_by_year(p, unit):
        t = p[p["day"].dt.month.between(*months)]
        return t.groupby([unit, t["day"].dt.year])["pressure"].mean().unstack()
    b = mean_by_year(panel, "barrio")
    rows = []
    for y in b.columns[1:]:
        g = np.log(b[y] / b[y - 1])
        if city is not None:
            c = mean_by_year(city, "barrio").loc["city"]
            g = g - np.log(c[y] / c[y - 1])
        else:
            g = g - g.median()
        rows.append(pd.DataFrame({"unit": g.index, "key": "annual_jan_aug", "year": y, "d_level_rel": g.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def dispersion(cy: pd.DataFrame, eligible: list) -> pd.DataFrame:
    """'Years look alike': how much barris differ in their year-on-year change, per measure, and whether the
    change persists from one year to the next (Spearman of 2023->24 change vs 2024->25 change)."""
    rows = []
    t = cy[cy["unit"].isin(eligible)]
    for k, g in t.groupby("key"):
        piv = g.pivot_table(index="unit", columns="year", values="d_level_rel")
        for y in piv.columns:
            s = piv[y].dropna()
            rows.append({"key": k, "year": int(y), "n_barris": len(s), "iqr": float(s.quantile(.75) - s.quantile(.25)),
                         "share_abs_gt_10pct": float((s.abs() > np.log(1.1)).mean())})
        ys = sorted(piv.columns)
        for a, b in zip(ys[:-1], ys[1:]):
            both = piv[[a, b]].dropna()
            if len(both) >= 10:
                rows.append({"key": k, "year": int(b), "persistence_spearman": float(spearmanr(both[a], both[b])[0]),
                             "persistence_n": len(both), "persistence_from": int(a)})
    out = pd.DataFrame(rows)
    return out.groupby(["key", "year"], as_index=False).first() if len(out) else out


# =========================================================================== 4. barri catalogue
def robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    return (s - med) / (mad if mad and np.isfinite(mad) else (s.std() or 1.0))


def barri_catalogue(ws: pd.DataFrame, wk: pd.DataFrame, panel: pd.DataFrame, cat: pd.DataFrame, names: pd.Series,
                    upto_year: int, z_cut: float = 2.0, min_rel_uplift: float = float(np.log(1.10))) -> pd.DataFrame:
    """What drives each barri's peaks, from windows up to `upto_year` (so the catalogue never reads the test year).

    For each key, the barri's mean relative uplift (vs the city) across instances; each column is turned into a
    robust z across barris; the barri's type is the key with the highest z above `z_cut`, provided the barri is at least
    10% above the city in that period (min_rel_uplift)."""
    w = ws[ws["year"] <= upto_year]
    by = w.groupby(["unit", "key"])["rel_uplift"].mean().unstack()
    wkd = wk[wk["year"] <= upto_year].groupby("unit")["uplift"].mean()
    by["weekend"] = wkd - wkd.median()
    ordinary = panel.merge(cat[["day", "ordinary", "year"]], on="day")
    ordinary = ordinary[ordinary["ordinary"] & (ordinary["year"] <= upto_year)]
    base = ordinary.groupby("barrio")["pressure"].mean()
    z = by.apply(robust_z)
    out = pd.DataFrame(index=by.index)
    out["name"] = names.reindex(out.index)
    out["ordinary_pressure"] = base.reindex(out.index)
    out["ordinary_pressure_z"] = robust_z(np.log(out["ordinary_pressure"]))
    for k in by.columns:
        out[f"uplift_{k}"] = by[k]
    for k in by.columns:
        out[f"z_{k}"] = z[k]

    def label(r):
        cand = {k: r[f"z_{k}"] for k in by.columns if pd.notna(r[f"z_{k}"]) and r[f"z_{k}"] > z_cut
                and pd.notna(r[f"uplift_{k}"]) and r[f"uplift_{k}"] > min_rel_uplift}
        if cand:
            k = max(cand, key=cand.get)
            return ("event: " if k not in ("summer", "christmas", "easter", "weekend") else "") + KEY_LABELS.get(k, k)
        if r["ordinary_pressure_z"] > 2:
            return "high all year (no marked peak)"
        return "no marked peak"
    out["type"] = out.apply(label, axis=1)
    out["peak_driver_strength"] = z.max(axis=1).reindex(out.index)
    out.index.name = "neighbourhood_code"
    return out.sort_values(["type", "ordinary_pressure"], ascending=[True, False])


# =========================================================================== 5. weekly profiles
def weekly_profile(panel: pd.DataFrame, city: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Barri x week (Monday): log(week / barri's median week), minus the same for the city when given, so the
    heatmap shows each barri's OWN peaks rather than the city's seasonality."""
    def wk(p, unit):
        t = p.assign(week=p["day"] - pd.to_timedelta(p["day"].dt.dayofweek, unit="D"))
        w = t.groupby([unit, "week"])["pressure"].mean().unstack()
        return np.log(w.div(w.median(axis=1), axis=0))
    out = wk(panel, "barrio")
    if city is not None:
        out = out - wk(city, "barrio").loc["city"].reindex(out.columns)
    return out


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
def saturated_set(panel: pd.DataFrame, cat: pd.DataFrame, pop: pd.DataFrame, sat_cfg: dict, upto_year: int) -> list:
    if sat_cfg.get("method") == "list":
        return [str(c).zfill(2) for c in sat_cfg["list"]]
    t = panel.merge(cat[["day", "year"]], on="day")
    t = t[(t["year"] <= upto_year)]
    big = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    m = t.groupby("barrio")["pressure"].mean()
    m = m[m.index.isin(big[big >= MIN_POP].index)]
    return list(m.nlargest(int(sat_cfg.get("k", 10))).index)


def flow_windows(od: pd.DataFrame, cat: pd.DataFrame, wins: pd.DataFrame, saturated: list, ref_days: int = 35,
                 min_coverage: float = 0.8, min_ref_daily_trips: float = 100) -> pd.DataFrame:
    """Per destination and window: uplift of inbound visitor trips, and the share arriving from the saturated set
    in the window vs on the reference days (no trip counts in the output)."""
    inbound = od.groupby(["day", "dest"], as_index=False)["trips"].sum()
    from_sat = od[od["origin"].isin(saturated)].groupby(["day", "dest"], as_index=False)["trips"].sum()
    panel = inbound.merge(from_sat, on=["day", "dest"], how="left", suffixes=("", "_sat")).fillna({"trips_sat": 0})
    a = window_stats(panel.rename(columns={"dest": "barrio"}), cat, wins, "trips", "barrio", ref_days, min_coverage)
    a = a[a["ref"] >= min_ref_daily_trips]          # tiny inbound volumes (15-trip censoring) give absurd uplifts
    out = []
    for _, w in wins.iterrows():
        inw = panel[panel["day"].between(w["start"], w["end"])]
        rd = _ref_days(cat, w["start"], w["end"], ref_days)
        inr = panel[panel["day"].isin(rd["day"])]
        if inw.empty or inr.empty:
            continue
        sw = inw.groupby("dest")[["trips", "trips_sat"]].sum()
        sr = inr.groupby("dest")[["trips", "trips_sat"]].sum()
        out.append(pd.DataFrame({"unit": sw.index, "window": w["window"],
                                 "sat_share_window": (sw["trips_sat"] / sw["trips"]).to_numpy(),
                                 "sat_share_ref": (sr["trips_sat"] / sr["trips"]).reindex(sw.index).to_numpy()}))
    s = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["unit", "window"])
    res = a.rename(columns={"uplift": "inbound_uplift"})[["unit", "key", "year", "window", "inbound_uplift"]]
    res = res.merge(s, on=["unit", "window"], how="left")
    res["sat_share_change_pp"] = (res["sat_share_window"] - res["sat_share_ref"]) * 100
    return res


def top_origin_shifts(od: pd.DataFrame, cat: pd.DataFrame, w: pd.Series, dest: str, ref_days: int = 35, top: int = 3):
    """Origins whose share of `dest`'s inbound trips rises most in window `w` (shares only)."""
    d = od[od["dest"] == dest]
    inw = d[d["day"].between(w["start"], w["end"])].groupby("origin")["trips"].sum()
    rd = _ref_days(cat, w["start"], w["end"], ref_days)
    inr = d[d["day"].isin(rd["day"])].groupby("origin")["trips"].sum()
    if inw.sum() <= 0 or inr.sum() <= 0:
        return pd.Series(dtype=float)
    sh = (inw / inw.sum()).sub(inr / inr.sum(), fill_value=0)
    return (sh * 100).nlargest(top)


# =========================================================================== event sanity check
def event_sanity(ws: pd.DataFrame) -> pd.DataFrame:
    """Events tied to one barri (Primavera Sound at the Fòrum, Festa de Gràcia): does that barri stand out in its own
    window? If the daily data cannot see these, it cannot see anything subtler."""
    rows = []
    for (key, year), g in ws[ws["scope"] != "city"].groupby(["key", "year"]):
        target = g["scope"].iloc[0]
        s = g.set_index("unit")["rel_uplift"].dropna()
        if target not in s.index:
            continue
        rows.append({"key": key, "year": year, "barri": target, "rel_uplift": float(s[target]),
                     "rank_of_73": int(s.rank(ascending=False)[target]), "n_barris": len(s),
                     "median_other": float(s.drop(target).median())})
    return pd.DataFrame(rows)
