"""RADAR-BCN | Event impact: how much does one dated event move visitors in the barri that hosts it, and in the others?

Built on periods.py (daily panels, day catalogue, window statistics). New here:

  1. geometry   venue (lat, lon) -> host barri (point in polygon) and distance from the venue to every barri polygon.
                numpy only (no geopandas), so it runs wherever the rest of the pack runs.
  2. effect     per event instance and barri: log uplift of visitors per resident on the event days over weekday-matched
                reference days around it, minus the same for the whole city.  The reference leaves out holidays and
                other events, and keeps the period the event sits in (Festa de Gracia is judged against other
                summer days, not against April).
  3. placebo    the same statistic on pseudo-events: windows of the same length and the same starting weekday, taken
                from ordinary days in the same context.  An effect only counts as seen if it stands out from them.
  4. rings      effect by distance from the venue (host, <=1 km, 1-2.5, 2.5-5, >5 km), observed against the placebo band;
                a one-parameter decay curve a*exp(-d/lambda) as a summary (exploratory).
  5. repeat     recurring events (Primavera 2023, 2024, 2025): is the host effect stable, and the spatial pattern too?
  6. flows      with daily mobility: extra trips from the other barris into the host, and from the host out to them.

Nothing here prints or stores visitor or trip counts: outputs are log ratios, ranks, p-values and shares (risk R10).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import periods as PR

RING_EDGES_KM = (1.0, 2.5, 5.0)
RING_ORDER = ("host", "near (<=1 km)", "mid (1-2.5 km)", "far (2.5-5 km)", "remote (>5 km)")
NEAREST_HOST = True                # venue in no barri polygon -> host = nearest barri (see venue_distances)
EDGE_TOLERANCE_KM = 0.1            # closer than this to a barri: a boundary/coastline artefact, not a venue outside the city
MIN_PAIR_REF_TRIPS = 15            # flows: pair needs at least this many trips per ordinary day (censoring threshold)


# =========================================================================== 1. geometry
@dataclass
class Geometry:
    rings: dict            # code -> list of (n, 2) arrays [lon, lat], outer rings only
    centroid: pd.DataFrame  # index code, columns lon, lat
    lat0: float

    def km(self, lon, lat):
        """Local equirectangular projection (km); fine at city scale."""
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        return np.column_stack([(lon - 2.15) * 111.32 * np.cos(np.radians(self.lat0)), (lat - self.lat0) * 110.57])


def load_geometry(path) -> Geometry:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rings = {}
    for f in d["features"]:
        pr = f["properties"]
        code = str(pr.get("BARRI", pr.get("CODI_UA", ""))).strip().zfill(2)
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings[code] = [np.asarray(p[0], float)[:, :2] for p in polys]
    allpts = np.vstack([r for v in rings.values() for r in v])
    geo = Geometry(rings, pd.DataFrame(columns=["lon", "lat"]), float(allpts[:, 1].mean()))
    cen = {}
    for code, rs in rings.items():
        best, area_best = None, -1.0
        for r in rs:
            xy = geo.km(r[:, 0], r[:, 1])
            x, y = xy[:, 0], xy[:, 1]
            cr = x * np.roll(y, -1) - np.roll(x, -1) * y
            a = cr.sum() / 2
            if abs(a) > area_best and abs(a) > 0:
                cx, cy = ((x + np.roll(x, -1)) * cr).sum() / (6 * a), ((y + np.roll(y, -1)) * cr).sum() / (6 * a)
                best, area_best = (cx, cy), abs(a)
        cen[code] = best
    cxy = np.array(list(cen.values()))
    lon = cxy[:, 0] / (111.32 * np.cos(np.radians(geo.lat0))) + 2.15
    lat = cxy[:, 1] / 110.57 + geo.lat0
    geo.centroid = pd.DataFrame({"lon": lon, "lat": lat}, index=list(cen))
    return geo


def _inside(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = (x2 - xs) * (y - ys) / (y2 - ys) + xs
    return bool(np.count_nonzero(cond & (x < xint)) % 2)


def _dist_to_boundary(pt: np.ndarray, poly: np.ndarray) -> float:
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((pt - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
    proj = a + t[:, None] * ab
    return float(np.sqrt(((pt - proj) ** 2).sum(1)).min())


def venue_distances(geo: Geometry, lat: float, lon: float, nearest_host: bool = NEAREST_HOST) -> pd.DataFrame:
    """Per barri: is it the venue's host, and the distance (km) from the venue to its polygon (0 inside).

    Host rule (one rule for every venue, see docs/EVENT_VENUES.md): the barri whose polygon contains the venue;
    if none does, the NEAREST barri (`host_basis` = "nearest"). Two cases end up there: a venue on the city edge
    that the generalised coastline/boundary leaves a few metres outside (Parc del Forum, Primavera Sound), and a
    venue outside the municipality whose visitors reach Barcelona through the nearest barri (Fira Gran Via,
    L'Hospitalet -> la Marina de Port). `nearest_host=False` gives the strict reading (no host) for a sensitivity run."""
    pt = geo.km([lon], [lat])[0]
    rows = []
    for code, rs in geo.rings.items():
        proj = [geo.km(r[:, 0], r[:, 1]) for r in rs]
        inside = any(_inside(pt, p) for p in proj)
        d = 0.0 if inside else min(_dist_to_boundary(pt, p) for p in proj)
        rows.append({"barri": code, "host": inside, "dist_km": d})
    out = pd.DataFrame(rows).set_index("barri")
    out["host_basis"] = np.where(out["host"], "contains", "")
    if nearest_host and not out["host"].any():
        near = out["dist_km"].idxmin()
        out.loc[near, ["host", "host_basis"]] = [True, "nearest"]
    out["host"] = out["host"].astype(bool)
    cxy = geo.km(geo.centroid["lon"], geo.centroid["lat"])
    out["centroid_km"] = np.sqrt(((cxy - pt) ** 2).sum(1))
    return out


def assign_rings(dist: pd.DataFrame, edges=RING_EDGES_KM) -> pd.Series:
    labels = np.select([dist["host"], dist["dist_km"] <= edges[0], dist["dist_km"] <= edges[1], dist["dist_km"] <= edges[2]],
                       list(RING_ORDER[:4]), RING_ORDER[4])
    return pd.Series(labels, index=dist.index, name="ring")


# =========================================================================== 2. event instances
def load_register(path) -> pd.DataFrame:
    r = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"key", "venue", "lat", "lon"}
    if not need <= set(r.columns):
        raise ValueError(f"event register needs columns {sorted(need)}; has {list(r.columns)}")
    r["lat"], r["lon"] = pd.to_numeric(r["lat"]), pd.to_numeric(r["lon"])
    if r["key"].duplicated().any():
        raise ValueError("event register: one venue per key (duplicate keys found)")
    return r


def event_instances(cal: pd.DataFrame, reg: pd.DataFrame, geo: Geometry) -> pd.DataFrame:
    """One row per dated event instance in the calendar, with its venue and host barri (None when outside / unknown)."""
    ev = cal[cal["kind"] == "event"].copy()
    ev["window"] = ev["key"] + "_" + ev["year"].astype(str)
    ev["n_days"] = (ev["end"] - ev["start"]).dt.days + 1
    ev = ev.merge(reg[["key", "venue", "lat", "lon"]], on="key", how="left")
    hosts = []
    for _, r in ev.iterrows():
        if pd.isna(r["lat"]):
            hosts.append((None, "", np.nan, "no venue (city-wide or not yet in the register)"))
            continue
        d = venue_distances(geo, r["lat"], r["lon"])
        h = d.index[d["host"]]
        if not len(h):
            hosts.append((None, "", float(d["dist_km"].min() * 1000), "outside Barcelona (no host: nearest_host is off)"))
            continue
        h, basis, dm = h[0], d.loc[h[0], "host_basis"], float(d.loc[h[0], "dist_km"] * 1000)
        if basis == "contains":
            pt = geo.km([r["lon"], ], [r["lat"], ])[0]
            bd = min(_dist_to_boundary(pt, geo.km(x[:, 0], x[:, 1])) for x in geo.rings[h])
            status = "inside Barcelona" + (f" (only {bd * 1000:.0f} m from the barri boundary: host assignment is fragile)" if bd < 0.3 else "")
        elif dm < EDGE_TOLERANCE_KM * 1000:
            status = f"city edge: {dm:.0f} m outside the barri polygon (boundary/coastline artefact); nearest barri is host"
        else:
            status = f"outside Barcelona: {dm:.0f} m from the nearest barri, which is used as the gateway host"
        hosts.append((h, basis, dm, status))
    ev["host"] = [x[0] for x in hosts]
    ev["host_basis"] = [x[1] for x in hosts]
    ev["host_dist_m"] = [x[2] for x in hosts]
    ev["venue_status"] = [x[3] for x in hosts]
    ev["scope_check"] = np.where(ev["scope"].eq("city") | ev["host"].isna(), "n/a",
                                 np.where(ev["scope"] == ev["host"], "scope = computed host", "MISMATCH: calendar scope differs from the venue's barri"))
    return ev.reset_index(drop=True)


def event_catalogue(cat: pd.DataFrame, ev: pd.Series) -> pd.DataFrame:
    """Day catalogue whose `ordinary` column is right for THIS event: no holiday, no event, and in the same
    periods as the event itself (Festa de Gracia in August is compared with other August days)."""
    days = cat[cat["day"].between(ev["start"], ev["end"])]
    own = set(",".join(days["period"]).split(",")) - {""}
    per = cat["period"].map(lambda s: set(s.split(",")) - {""})
    ordinary = (cat["holiday"] == "") & (cat["event"] == "") & per.map(lambda s: s == own)
    return cat.assign(ordinary=ordinary)


def placebo_windows(cat2: pd.DataFrame, ev: pd.Series, n: int, rng: np.random.Generator, keep_away_days: int = 7) -> pd.DataFrame:
    """Pseudo-events: same length, same starting weekday, every day ordinary for this event, not touching a real
    instance of the same event (+- keep_away_days)."""
    L = int(ev["n_days"])
    ok = cat2.set_index("day")["ordinary"]
    days = ok.index
    starts = []
    for s in days[days.dayofweek == ev["start"].dayofweek]:
        win = pd.date_range(s, periods=L)
        if win[-1] > days.max() or not ok.reindex(win).fillna(False).all():
            continue
        if abs((s - ev["start"]).days) <= L + keep_away_days:
            continue
        starts.append(s)
    if not starts:
        return pd.DataFrame(columns=["start", "end", "key", "year", "window", "scope"])
    pick = rng.choice(len(starts), size=min(n, len(starts)), replace=False)
    rows = [{"start": starts[i], "end": starts[i] + pd.Timedelta(days=L - 1), "key": "placebo_" + ev["key"],
             "year": starts[i].year, "window": f"placebo_{ev['key']}_{k}", "scope": ev["scope"]} for k, i in enumerate(pick)]
    return pd.DataFrame(rows)


def window_effects(b, c, cat2, wins, ref_days: int, min_cov: float) -> pd.DataFrame:
    ws_b = PR.window_stats(b, cat2, wins, ref_days=ref_days, min_coverage=min_cov)
    ws_c = PR.window_stats(c, cat2, wins, ref_days=ref_days, min_coverage=min_cov) if c is not None else None
    return PR.relative_to_city(ws_b, ws_c)


# =========================================================================== 3. one event vs its placebo windows
def _ring_stat(eff: pd.Series, ring: pd.Series, eligible: set) -> pd.Series:
    """Median relative uplift per ring over eligible barris (the host is always reported on its own)."""
    df = pd.DataFrame({"v": eff, "ring": ring}).dropna()
    df = df[df.index.isin(eligible) | (df["ring"] == "host")]
    return df.groupby("ring")["v"].median().reindex(RING_ORDER)


def analyse_event(b, c, cat, ev: pd.Series, dist: Optional[pd.DataFrame], eligible: Iterable[str], cfg: dict,
                  rng: np.random.Generator) -> dict:
    """Observed effect, placebo band and rings for one event instance. `dist` = venue_distances(...) or None."""
    eligible = set(eligible)
    cat2 = event_catalogue(cat, ev)
    ref_days, min_cov = cfg["ref_days"], cfg["min_window_coverage"]
    w = pd.DataFrame([{"start": ev["start"], "end": ev["end"], "key": ev["key"], "year": int(ev["year"]),
                       "window": ev["window"], "scope": ev["scope"]}])
    pl = placebo_windows(cat2, ev, cfg["n_placebo"], rng)
    allw = pd.concat([w, pl], ignore_index=True) if len(pl) else w
    eff = window_effects(b, c, cat2, allw, ref_days, min_cov)
    if ev["window"] not in set(eff["window"]):
        return {"window": ev["window"], "status": "outside the data range or too few days", "units": None}
    rel = eff.pivot(index="unit", columns="window", values="rel_uplift")
    if cfg.get("benchmark") == "none":
        # city-wide event: the city series carries the event itself, so each barri is read on its own (season and
        # weekday are handled by its reference days and by the placebo windows)
        rel = eff.pivot(index="unit", columns="window", values="uplift")
    elif dist is not None and cfg.get("benchmark", "city") == "remote":
        # alternative baseline: barris more than 5 km from the venue (instead of the whole city, which contains the event)
        ring0 = assign_rings(dist, cfg["ring_edges_km"])
        rem = [u for u in ring0.index[ring0 == "remote (>5 km)"] if u in eligible and u in rel.index]
        up = eff.pivot(index="unit", columns="window", values="uplift")
        rel = up.sub(up.loc[rem].median(axis=0), axis=1)
    o = rel[ev["window"]].dropna()
    null = rel.drop(columns=ev["window"]).reindex(o.index)
    n_pl = null.shape[1]
    out = {"window": ev["window"], "key": ev["key"], "year": int(ev["year"]), "n_placebo": int(n_pl),
           "benchmark": cfg.get("benchmark", "city"),
           "status": "ok" if n_pl >= cfg["min_placebo"] else f"few placebo windows ({n_pl})"}
    units = pd.DataFrame({"rel_uplift": o})
    units["null_median"] = null.median(axis=1).reindex(units.index) if n_pl else np.nan
    units["excess"] = units["rel_uplift"] - units["null_median"]
    if n_pl:
        nn = null.notna().sum(axis=1)
        units["p_value"] = ((1 + null.ge(o, axis=0).sum(axis=1)) / (1 + nn)).where(nn > 0)
        units["null_p95"] = null.quantile(0.95, axis=1)
        units["n_placebo"] = nn
    else:
        units["p_value"], units["null_p95"], units["n_placebo"] = np.nan, np.nan, 0
    if dist is not None:
        ring = assign_rings(dist, cfg["ring_edges_km"])
        units = units.join(dist[["host", "dist_km", "centroid_km"]]).join(ring)
        units["eligible"] = units.index.isin(eligible)
        # rings: observed vs null of the same statistic on every placebo window
        obs_r = _ring_stat(o, ring, eligible)
        null_r = pd.DataFrame({k: _ring_stat(null[k], ring, eligible) for k in null.columns}) if n_pl else pd.DataFrame()
        rr = []
        for r in RING_ORDER:
            if pd.isna(obs_r.get(r)):
                continue
            nv = null_r.loc[r].dropna() if n_pl and r in null_r.index else pd.Series(dtype=float)
            rr.append({"window": ev["window"], "ring": r, "n_barris": int(((ring == r) & (ring.index.isin(eligible) | (r == "host"))
                                                                             & o.reindex(ring.index).notna()).sum()),
                       "observed": float(obs_r[r]), "null_median": float(nv.median()) if len(nv) else np.nan,
                       "null_p95": float(nv.quantile(0.95)) if len(nv) else np.nan,
                       "excess": float(obs_r[r] - nv.median()) if len(nv) else np.nan,
                       "p_value": float((1 + (nv >= obs_r[r]).sum()) / (1 + len(nv))) if len(nv) else np.nan,
                       "n_placebo": int(len(nv))})
        out["rings"] = pd.DataFrame(rr)
        out["decay"] = decay_fit(units)
    out["units"] = units.reset_index().rename(columns={"unit": "barri"})
    return out


def decay_fit(units: pd.DataFrame, lambdas=np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12])) -> dict:
    """excess ~ c + a * exp(-d / lambda) over eligible non-host barris; a >= 0, lambda on a grid. The intercept c
    absorbs the baseline offset (the city series contains the event). Exploratory summary, not a test."""
    u = units[(~units["host"].astype(bool)) & units["eligible"]].dropna(subset=["excess", "dist_km"])
    if len(u) < 15:
        return {"a": np.nan, "lambda_km": np.nan, "intercept": np.nan, "r2": np.nan, "n": len(u)}
    y, d = u["excess"].to_numpy(), u["dist_km"].to_numpy()
    sst = ((y - y.mean()) ** 2).sum()
    best = (np.inf, np.nan, np.nan, np.nan)
    for lam in lambdas:
        x = np.exp(-d / lam)
        xc = x - x.mean()
        a = max(0.0, float((xc * (y - y.mean())).sum() / (xc * xc).sum()))
        c0 = float(y.mean() - a * x.mean())
        sse = ((y - c0 - a * x) ** 2).sum()
        if sse < best[0]:
            best = (sse, a, lam, c0)
    return {"a": best[1], "lambda_km": float(best[2]), "intercept": best[3],
            "r2": float(1 - best[0] / sst) if sst > 0 else np.nan, "n": len(u),
            "spearman_dist": float(spearmanr(d, y)[0])}


def run_events(b, c, cat, inst: pd.DataFrame, geo: Geometry, eligible, cfg: dict, seed: int = 11) -> dict:
    """All analysable instances. Returns dict of tables."""
    rng = np.random.default_rng(seed)
    summ, rings, units, decay = [], [], [], []
    for _, ev in inst.iterrows():
        dist = venue_distances(geo, ev["lat"], ev["lon"]) if pd.notna(ev["lat"]) else None
        res = analyse_event(b, c, cat, ev, dist, eligible, cfg, rng)
        row = {"window": ev["window"], "key": ev["key"], "year": int(ev["year"]), "name": ev["name"], "venue_status": ev["venue_status"],
               "host": ev["host"], "host_basis": ev.get("host_basis", ""), "scope_check": ev["scope_check"], "status": res["status"], "n_placebo": res.get("n_placebo", 0)}
        if res.get("units") is None or dist is None:
            summ.append(row)
            continue
        u = res["units"].assign(window=ev["window"])
        units.append(u)
        if pd.notna(ev["host"]) and "rings" in res:
            h = res["rings"][res["rings"]["ring"] == "host"]
            if len(h):
                row.update({f"host_{k}": h.iloc[0][k] for k in ("observed", "null_median", "null_p95", "excess", "p_value")})
        rings.append(res["rings"])
        decay.append({"window": ev["window"], **res["decay"]})
        summ.append(row)
    return {"summary": pd.DataFrame(summ),
            "rings": pd.concat(rings, ignore_index=True) if rings else pd.DataFrame(),
            "units": pd.concat(units, ignore_index=True) if units else pd.DataFrame(),
            "decay": pd.DataFrame(decay)}


def pooled_rings(rings: pd.DataFrame) -> pd.DataFrame:
    """Across instances: median excess per ring and the share of instances clearly above the placebo band (p <= 0.10)."""
    if rings.empty:
        return pd.DataFrame()
    g = rings.groupby("ring")
    out = pd.DataFrame({"n_instances": g.size(), "median_excess_log": g["excess"].median(),
                        "share_p_le_0.10": g["p_value"].apply(lambda s: float((s <= 0.10).mean()))}).reindex(RING_ORDER).dropna(how="all")
    out["median_excess_pct"] = (np.exp(out["median_excess_log"]) - 1) * 100
    return out


# =========================================================================== 5. repeatability
def repeatability(units: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Recurring events: Spearman of the barri-level excess between years (host and non-eligible barris left out)."""
    rows = []
    for key, g in summary.groupby("key"):
        wins = g.sort_values("year")["window"].tolist()
        if len(wins) < 2:
            continue
        piv = (units[units["window"].isin(wins) & ~units["host"].astype(bool) & units["eligible"]]
               .pivot(index="barri", columns="window", values="excess"))
        for i in range(len(wins) - 1):
            a, b_ = wins[i], wins[i + 1]
            if a in piv and b_ in piv:
                d = piv[[a, b_]].dropna()
                if len(d) >= 15:
                    rows.append({"key": key, "from": a, "to": b_, "n_barris": len(d), "spearman_excess": float(spearmanr(d[a], d[b_])[0])})
    return pd.DataFrame(rows)


# =========================================================================== 6. flows (daily mobility, optional)
def _pair_panel(od: pd.DataFrame, host: str, direction: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    if direction == "to_host":
        d = od[od["dest"] == host].groupby(["day", "origin"], as_index=False)["trips"].sum().rename(columns={"origin": "unit"})
    else:
        d = od[od["origin"] == host].groupby(["day", "dest"], as_index=False)["trips"].sum().rename(columns={"dest": "unit"})
    d = d[d["unit"] != host]
    full = d.pivot(index="day", columns="unit", values="trips").reindex(days).fillna(0)   # absent = censored = 0
    return full.stack().rename("trips").reset_index().rename(columns={"level_0": "day", "unit": "unit"})


def flow_effects(od: pd.DataFrame, cat: pd.DataFrame, ev: pd.Series, dist: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """For an event with a host barri: per pair (other barri <-> host) uplift of daily visitor trips on the event days
    over weekday-matched ordinary days; summarised by ring. Pairs under MIN_PAIR_REF_TRIPS per ordinary day are
    dropped (censoring makes tiny volumes jump)."""
    host = ev["host"]
    if pd.isna(host) or od is None:
        return pd.DataFrame()
    cat2 = event_catalogue(cat, ev)
    ring = assign_rings(dist, cfg["ring_edges_km"])
    w = pd.DataFrame([{"start": ev["start"], "end": ev["end"], "key": ev["key"], "year": int(ev["year"]),
                       "window": ev["window"], "scope": ev["scope"]}])
    days = pd.DatetimeIndex(cat2["day"])
    rows = []
    for direction in ("to_host", "from_host"):
        panel = _pair_panel(od, host, direction, days)
        if panel.empty:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            ws = PR.window_stats(panel.rename(columns={"trips": "pressure"}), cat2, w, value="pressure", unit="unit",
                                 ref_days=cfg["ref_days"], min_coverage=cfg["min_window_coverage"])
        ws = ws[(ws["ref"] >= MIN_PAIR_REF_TRIPS) & (ws["level"] > 0) & np.isfinite(ws["uplift"])]
        if ws.empty:
            continue
        ws["extra"] = (ws["level"] - ws["ref"]).clip(lower=0)
        ws["ring"] = ws["unit"].map(ring)
        tot = ws["extra"].sum()
        g = ws.groupby("ring")
        t = pd.DataFrame({"n_pairs": g.size().astype(int), "median_uplift_log": g["uplift"].median(),
                          "share_of_extra_trips": g["extra"].sum() / tot if tot > 0 else np.nan}).reindex(RING_ORDER).dropna(how="all")
        t.insert(0, "direction", direction)
        t.insert(0, "window", ev["window"])
        rows.append(t.reset_index().rename(columns={"index": "ring"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
