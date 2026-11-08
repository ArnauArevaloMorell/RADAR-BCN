"""Synthetic neighbourhood-to-neighbourhood mobility, Jan 2023 - Aug 2025.

NOT real data. It exists to test the pipeline end to end without touching the confidential
Telefonica files. It uses the REAL public population (denominators) and plants a known story:

* PLANTED_SATURATED: heavy visitor attractors that also send many trips to other areas.
* PLANTED_EMERGING: trips from the saturated set into these areas grow in 2024 (the leading
  signal) and their overall inbound pressure jumps in Jan-Aug 2025 (the outcome to anticipate).
* Seasonality, a city-wide trend, per-pair noise, nuisance drifts and the 15-trip censoring
  (flows < 15 published as 0) are included so the test is not trivially clean.

If the pipeline cannot recover PLANTED_SATURATED / PLANTED_EMERGING here, it will not work on
the real data either.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spillover import CENSOR_THRESHOLD, VALID_CODES

PLANTED_SATURATED = ["01", "02", "03", "04", "06", "07", "10", "31", "67", "68"]
PLANTED_EMERGING = ["08", "09", "11", "32", "64", "65", "66", "69"]
SEASON = np.array([0.80, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.30, 1.10, 1.00, 0.90, 0.95])


def make_synthetic_flows(pop: pd.DataFrame, seed: int = 7, start: str = "2023-01-01",
                         end: str = "2025-08-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    codes = np.array(VALID_CODES)
    n = len(codes)
    sat = np.isin(codes, PLANTED_SATURATED)
    emg = np.isin(codes, PLANTED_EMERGING)

    attract = rng.lognormal(0, 0.5, n) * np.where(sat, 6.0, 1.0)
    out_boost = np.where(sat, 3.0, 1.0)
    nuis_spill = rng.normal(0, 0.06, n)      # persistent drift of S->dest flows (unrelated to the story)
    nuis_all = rng.normal(0, 0.05, n)        # persistent drift of all inbound flows (noise in the outcome)
    oi, di = np.nonzero(~np.eye(n, dtype=bool))

    frames = []
    for m in pd.date_range(start, end, freq="MS"):
        yr = m.year
        py = min(yr, int(pop["year"].max()))
        p = (pop[pop["year"] == py].set_index("neighbourhood_code")["resident_population"]
             .reindex(codes).to_numpy(float))
        lam = 20.0 * np.outer((p / 1e4) ** 0.8 * out_boost, attract * (p / 1e4) ** 0.3)
        lam *= SEASON[m.month - 1] * 1.05 ** (yr - 2023)
        lam *= np.exp(nuis_all * (yr - 2023))[None, :]
        lam[sat, :] *= np.exp(nuis_spill * (yr - 2023))[None, :]
        if yr >= 2024:                                   # leading signal: S -> emerging
            lam[np.ix_(sat, emg)] *= 1 + 0.30 * (yr - 2023)
        if yr == 2025:                                   # outcome: overall pressure jumps in emerging areas
            lam[:, emg] *= 1.25
        lam *= rng.lognormal(0, 0.25, lam.shape)
        trips = rng.poisson(lam)
        trips[trips < CENSOR_THRESHOLD] = 0
        frames.append(pd.DataFrame({"date": m, "origin_code": codes[oi], "dest_code": codes[di],
                                    "trips": trips[oi, di]}))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------------- tourism (T4 / T1)
def make_synthetic_tourism(pop: pd.DataFrame, seed: int = 11, start: str = "2023-01-01",
                           end: str = "2025-08-01", scheme: str = "district_seq") -> dict:
    """Synthetic unique visitors by barri x month x origin x tourist/day-tripper (T4) and city totals (T1).

    NOT real data.  Same planted story as the mobility generator, now in the visitor counts:
      saturated areas : high visitors per resident, high international and tourist shares
      emerging areas  : modest extra growth and a shift towards international/tourist visitors in 2024 (the
                        leading signals), then a jump in visitors per resident in 2025 (the outcome)
    Segments under 15 visitors are written as 'NA' (suppressed).  T1 is the city-level unique count, which is
    deliberately ~60% of the sum of the barris (the same person visits several barris), so any code that adds
    barris up to get the city will be visibly wrong.
    """
    from fixture import raw_code                      # local import: fixture is only needed for the raw code format
    rng = np.random.default_rng(seed)
    codes = np.array(VALID_CODES)
    n = len(codes)
    sat = np.isin(codes, PLANTED_SATURATED)
    emg = np.isin(codes, PLANTED_EMERGING)

    base_vp = rng.lognormal(np.log(0.5), 0.5, n) * np.where(sat, 6.0, 1.0)
    intl0 = np.clip(0.30 + 0.25 * sat + rng.normal(0, 0.05, n), 0.08, 0.80)
    nat0 = np.clip(0.20 + rng.normal(0, 0.03, n), 0.05, 0.30)
    tour0 = np.clip(0.55 + 0.25 * sat + rng.normal(0, 0.05, n), 0.2, 0.95)
    nuis_vp, nuis_i, nuis_t = rng.normal(0, 0.06, n), rng.normal(0, 0.02, n), rng.normal(0, 0.02, n)

    rows, city = [], []
    for m in pd.date_range(start, end, freq="MS"):
        yr = m.year
        py = min(yr, int(pop["year"].max()))
        p = (pop[pop["year"] == py].set_index("neighbourhood_code")["resident_population"]
             .reindex(codes).to_numpy(float))
        vp = base_vp * SEASON[m.month - 1] * 1.05 ** (yr - 2023) * np.exp(nuis_vp * (yr - 2023))
        vp = vp * np.where(emg, {2023: 1.0, 2024: 1.10, 2025: 1.43}[yr], 1.0)
        intl = np.clip(intl0 + nuis_i * (yr - 2023) + np.where(emg & (yr >= 2024), 0.04, 0.0), 0.05, 0.85)
        tour = np.clip(tour0 + nuis_t * (yr - 2023) + np.where(emg & (yr >= 2024), 0.04, 0.0), 0.1, 0.98)
        nat = np.minimum(nat0, 0.9 - intl)
        reg = 1 - intl - nat
        V = p * vp * rng.lognormal(0, 0.06, n)
        seg = {("Internacional", "Turista"): V * intl * tour, ("Internacional", "Excursionista"): V * intl * (1 - tour),
               ("Nacional", "Turista"): V * nat * tour, ("Nacional", "Excursionista"): V * nat * (1 - tour),
               ("Regional", "Excursionista"): V * reg}
        tot = {k: np.round(v * rng.lognormal(0, 0.04, n)) for k, v in seg.items()}
        for (o, t), arr in tot.items():
            vis = np.where(arr < 15, np.nan, arr)
            rows.append(pd.DataFrame({
                "año": yr, "mes": f"{yr}{m.month:02d}", "cod_municipio": "08019", "desc_municipio": "Barcelona",
                "cod_barrio": [raw_code(int(c), scheme, digits=9) for c in codes],
                "origen": o, "tipo_visitante": t, "visitantes": vis}))
            city.append({"año": yr, "mes": f"{yr}{m.month:02d}", "cod_municipio": "08019",
                         "desc_municipio": "Barcelona", "origen": o, "tipo_visitante": t,
                         "visitantes": round(float(np.nansum(arr) * 0.6))})
    t4 = pd.concat(rows, ignore_index=True)
    t4["visitantes"] = t4["visitantes"].map(lambda v: "NA" if pd.isna(v) else str(int(v)))
    return {"T4": t4, "T1": pd.DataFrame(city)}
