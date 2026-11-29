"""FAKE data with a planted event story, to check events/model.py recovers it. NOT real data.

Starts from make_synthetic_daily.make_daily (T5, T2, daily trips) and then plants, per event in PLANTS:
    visitors in barri b on the event days  x  (1 + A * exp(-d_b / lambda))      d_b = km from the venue to barri b
    (and the same factor on the city series, and on the trips into / out of the host barri)
Events not in PLANTS get nothing: Sonar is the NEGATIVE CONTROL (the method must not find an effect there).
The two events that make_daily already boosts (Primavera in 69, Festa de Gracia in 31) are renamed for the generator so
that the planted pattern is the only one.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from events import model as EV
from synthetic import daily_data as MS

# key: (amplitude A at the venue, decay length lambda in km)
PLANTS = {"primavera": (1.0, 1.5), "festa_gracia": (0.8, 1.0), "mwc": (0.25, 4.0)}


def make_events_daily(pop: pd.DataFrame, cal: pd.DataFrame, geo: EV.Geometry, reg: pd.DataFrame, seed: int = 5) -> dict:
    cal_gen = cal.copy()
    cal_gen["key"] = cal_gen["key"].replace({"primavera": "primavera_x", "festa_gracia": "festa_gracia_x"})
    s = MS.make_daily(pop, cal_gen, seed=seed)
    t5, t2, od = s["T5"].copy(), s["T2"].copy(), s["od"].copy()
    raw2off = dict(zip(s["codemap"]["code"], s["codemap"]["official"]))
    t5["barrio"] = t5["cod_barrio"].map(raw2off)
    num = pd.to_numeric(t5["visitantes"], errors="coerce")
    inst = EV.event_instances(cal, reg, geo)
    day_of = pd.to_datetime(t5["date_dt"])
    factor = pd.Series(1.0, index=t5.index)
    city_factor = {}
    planted = []
    for _, ev in inst.iterrows():
        if ev["key"] not in PLANTS or pd.isna(ev["lat"]):
            continue
        A, lam = PLANTS[ev["key"]]
        dist = EV.venue_distances(geo, ev["lat"], ev["lon"])
        f_b = 1 + A * np.exp(-dist["dist_km"] / lam)
        m = day_of.between(ev["start"], ev["end"])
        factor[m] = t5.loc[m, "barrio"].map(f_b).astype(float)
        # the city series moves by the average gain over the barris, weighted by their typical level
        w = num[m].groupby(t5.loc[m, "barrio"]).mean()
        cf = float((w * f_b.reindex(w.index)).sum() / w.sum())
        for d in pd.date_range(ev["start"], ev["end"]):
            city_factor[d] = cf
        if pd.notna(ev["host"]):
            host = ev["host"]
            mo = od["day"].map(lambda x: pd.Timestamp(x)).between(ev["start"], ev["end"])
            mi = mo & (od["dest"] == host)
            od.loc[mi, ["Internacional", "Nacional", "Regional"]] *= (1 + A)
            mf = mo & (od["origin"] == host)
            od.loc[mf, ["Internacional", "Nacional", "Regional"]] *= od.loc[mf, "dest"].map(f_b).to_numpy()[:, None]
        planted.append({"window": ev["window"], "A": A, "lambda_km": lam})
    num2 = np.round(num * factor)
    t5["visitantes"] = np.where(num.isna(), "NA", np.where(num2 < 15, "NA", num2.fillna(0).astype(int).astype(str)))
    t5 = t5.drop(columns="barrio")
    if city_factor:
        dc = pd.to_datetime(t2["date_dt"]).map(lambda d: city_factor.get(d, 1.0))
        t2["visitantes"] = np.round(pd.to_numeric(t2["visitantes"], errors="coerce") * dc)
    s["T5"], s["T2"], s["od"], s["planted"] = t5, t2, od, pd.DataFrame(planted)
    return s


def write_synthetic_events(dirpath, pop, cal, geo, reg) -> dict:
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    s = make_events_daily(pop, cal, geo, reg)
    zp = d / "turismo_daily.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in (("visitantes_unicos_barrio_date_dt.csv", s["T5"]), ("visitantes_unicos_municipio_date_dt.csv", s["T2"])):
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            zf.writestr(name, buf.getvalue())
    s["od"].to_csv(d / "mobility_daily_od.csv.gz", index=False)
    s["codemap"].to_csv(d / "codemap.csv", index=False)
    return {"tourism_zip": str(zp), "mobility_daily": str(d / "mobility_daily_od.csv.gz"), "codemap": str(d / "codemap.csv"),
            "planted": s["planted"]}
