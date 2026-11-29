"""FAKE daily data (T5 barri x day, T2 city x day, daily barri-to-barri trips) for the critical-period analysis.

NOT real data. It uses the real public population and plants a known story, so run_periods.py can be checked:
  * PEAK_RISERS: their Easter and summer peaks grow faster than the city every year (2023 -> 2024 -> 2025).
    The signal check must find them; their Jan-Aug average barely moves (other months compensate).
  * Primavera Sound lifts barri 70 (el Besòs i el Maresme, home of the Parc del Fòrum) and the Festa de Gràcia lifts barri 31.
  * CHRISTMAS_BARRIS peak at Christmas, BEACH_BARRIS in summer, barri 03 also at weekends.
  * Every barri gets a random, NON-persistent shock in each window instance (noise the method must not chase).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from shared.barris import VALID_CODES

PEAK_RISERS = ["08", "09", "32", "65", "66"]
CHRISTMAS_BARRIS = ["02", "07"]
BEACH_BARRIS = ["03", "67", "68"]
SATURATED = ["01", "02", "03", "04", "06", "07", "10", "31", "67", "68"]


RESIDENT_PLANTS = {"sant_joan": (BEACH_BARRIS, 2.0), "summer": (SATURATED, 0.85)}   # residents: beach on Sant Joan, avoid crowds


def add_resident_trips(od: pd.DataFrame, pop: pd.DataFrame, cal: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Residents' trips between barris (segment Residente), own random stream. Planted: on Sant Joan residents go to
    the beach barris (x2), in summer they avoid the saturated barris (x0.85). Weekends x1.15."""
    rng = np.random.default_rng(seed)
    od = od.copy()
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    day = pd.to_datetime(od["day"])
    m = np.ones(len(od))
    m *= np.where(day.dt.dayofweek >= 5, 1.15, 1.0)
    for key, (barris, f) in RESIDENT_PLANTS.items():
        for _, r in cal[(cal["key"] == key) & cal["kind"].isin(["period", "event"])].iterrows():
            m *= np.where(day.between(r["start"], r["end"]) & od["dest"].isin(barris), f, 1.0)
    base = od["dest"].map(latest).fillna(10_000).to_numpy(float) * 0.004
    od["Residente"] = np.round(base * m * rng.lognormal(0, 0.08, len(od)))
    return od


def _in(days, a, b):
    return (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))


def make_daily(pop: pd.DataFrame, cal: pd.DataFrame, seed: int = 5, start="2023-01-01", end="2025-08-31") -> dict:
    from synthetic.fixture import raw_code
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    codes = np.array(VALID_CODES)
    n, T = len(codes), len(days)
    isin = lambda lst: np.isin(codes, lst)
    base = rng.lognormal(np.log(0.25), 0.5, n) * np.where(isin(SATURATED), 5.0, 1.0)
    doy = days.dayofyear.to_numpy()
    season = 1 + 0.25 * np.sin(2 * np.pi * (doy - 105) / 365.25)
    wkend = days.dayofweek.to_numpy() >= 5
    yr = days.year.to_numpy()
    lam = base[:, None] * season[None, :] * 1.03 ** (yr - 2023)[None, :]
    lam *= np.where(wkend, 1.12, 1.0)[None, :]
    lam[isin(["03"]), :] *= np.where(wkend, 1.30, 1.0)[None, :]
    w = cal[cal["kind"].isin(["period", "event"])]
    for _, r in w.iterrows():
        m = _in(days, r["start"], r["end"])
        if not m.any():
            continue
        y = r["end"].year
        shock = rng.lognormal(0, 0.05, n)                                    # non-persistent noise
        mult = np.ones(n) * shock
        if r["key"] == "summer":
            mult *= 1.10
            mult[isin(BEACH_BARRIS)] *= 1.5
        if r["key"] == "easter":
            mult *= 1.12
        if r["key"] == "christmas":
            mult *= 1.05
            mult[isin(CHRISTMAS_BARRIS)] *= 1.45
        if r["key"] in ("summer", "easter"):
            mult[isin(PEAK_RISERS)] *= 1.30 ** (y - 2023)                    # the planted persistent signal
        if r["key"] == "primavera":
            mult[isin(["70"])] *= 2.0
        if r["key"] == "festa_gracia":
            mult[isin(["31"])] *= 1.8
        lam[:, m] *= mult[:, None]
    # peak risers lose a little outside their peaks, so their Jan-Aug average hardly moves
    lam[isin(PEAK_RISERS), :] *= (0.97 ** (yr - 2023))[None, :]
    lam *= rng.lognormal(0, 0.05, lam.shape)

    pt = pop.pivot_table(index="neighbourhood_code", columns="year", values="resident_population").reindex(codes)
    py = np.minimum(yr, pt.columns.max())
    P = pt.to_numpy()[:, [list(pt.columns).index(v) for v in py]]
    V = lam * P
    intl = np.clip(0.30 + 0.25 * isin(SATURATED) + rng.normal(0, 0.05, n), 0.08, 0.8)[:, None]
    nat = 0.18
    tour = np.clip(0.5 + 0.2 * isin(SATURATED) + rng.normal(0, 0.05, n), 0.2, 0.9)[:, None]
    seg = {("Internacional", "Turista"): V * intl * tour, ("Internacional", "Excursionista"): V * intl * (1 - tour),
           ("Nacional", "Turista"): V * nat * tour, ("Nacional", "Excursionista"): V * nat * (1 - tour),
           ("Regional", "Excursionista"): V * (1 - intl - nat)}
    raw = np.array([raw_code(int(c), "district_seq", digits=9) for c in codes])
    rows, city = [], []
    dstr = days.strftime("%Y-%m-%d").to_numpy()
    for (o, t), arr in seg.items():
        arr = np.round(arr)
        vis = np.where(arr < 15, np.nan, arr)
        rows.append(pd.DataFrame({"date_dt": np.tile(dstr, n), "cod_municipio": "08019", "desc_municipio": "Barcelona",
                                  "cod_barrio": np.repeat(raw, T), "origen": o, "tipo_visitante": t,
                                  "visitantes": vis.reshape(-1)}))
        city.append(pd.DataFrame({"date_dt": dstr, "cod_municipio": "08019", "desc_municipio": "Barcelona",
                                  "origen": o, "tipo_visitante": t, "visitantes": np.round(arr.sum(axis=0) * 0.6)}))
    t5 = pd.concat(rows, ignore_index=True)
    t5["visitantes"] = t5["visitantes"].map(lambda v: "NA" if pd.isna(v) else str(int(v)))
    t2 = pd.concat(city, ignore_index=True)

    # daily trips: inbound visitor trips proportional to visitors; 6 origins per destination, 40% from saturated
    od = []
    sat = [c for c in SATURATED]
    for j, d in enumerate(codes):
        origins = list(rng.choice([c for c in sat if c != d], 3, replace=False)) + \
                  list(rng.choice([c for c in codes if c != d and c not in sat], 3, replace=False))
        share = np.array([0.15, 0.15, 0.10, 0.2, 0.2, 0.2])
        tot = V[j] * 0.08
        for o, s in zip(origins, share):
            tr = np.round(tot * s * rng.lognormal(0, 0.1, T))
            tr[tr < 15] = 0
            od.append(pd.DataFrame({"day": dstr, "origin": o, "dest": d, "Internacional": np.round(tr * 0.4),
                                    "Nacional": np.round(tr * 0.2), "Regional": np.round(tr * 0.4), "Residente": 0}))
    od = pd.concat(od, ignore_index=True)
    od = od[od[["Internacional", "Nacional", "Regional"]].sum(axis=1) > 0]
    od = add_resident_trips(od, pop, cal, seed + 1)
    codemap = pd.DataFrame({"code": raw, "name": pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")
                            ["neighbourhood_name"].reindex(codes).to_numpy(), "official": codes})
    return {"T5": t5, "T2": t2, "od": od, "codemap": codemap}


def write_synthetic_daily(dirpath, pop: pd.DataFrame, cal: pd.DataFrame, end: str = "2025-08-31") -> dict:
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    s = make_daily(pop, cal, end=end)
    zp = d / "turismo_daily.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in (("visitantes_unicos_barrio_date_dt.csv", s["T5"]), ("visitantes_unicos_municipio_date_dt.csv", s["T2"])):
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            zf.writestr(name, buf.getvalue())
    s["od"].to_csv(d / "mobility_daily_od.csv.gz", index=False)
    s["codemap"].to_csv(d / "codemap.csv", index=False)
    return {"tourism_zip": str(zp), "mobility_daily": str(d / "mobility_daily_od.csv.gz"), "codemap": str(d / "codemap.csv")}
