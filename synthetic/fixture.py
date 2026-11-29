"""RADAR-BCN | Fake Telefonica files in the REAL column layout, for dry-runs and tests.

Nothing here is real data.  It writes a zip with an M1-style daily barrio->barrio file (columns exactly as in
the data dictionary) so the profiler and the aggregator can be exercised before anyone touches the
confidential files.  Dry run:

    python -m synthetic.fixture --out /tmp/fake_movilidad.zip
    python profile_telefonica.py /tmp/fake_movilidad.zip
    python -m data_prep.aggregate_mobility /tmp/fake_movilidad.zip --out /tmp/fake_monthly.csv
"""
from __future__ import annotations

import argparse
import io
import zipfile

import numpy as np
import pandas as pd

from shared import codes as C

SEGMENTS = ("Internacional", "Nacional", "Regional", "Residente")
DOW_ES = ("Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo")
M1_COLUMNS = ["day", "day_of_the_week", "month", "origen", "municipio_origen", "municipio_origen_name",
              "barrio_origen", "barrio_origen_name", "municipio_destino", "municipio_destino_name",
              "barrio_destino", "barrio_destino_name", "viajes"]


def raw_code(n: int, scheme: str = "district_seq", digits: int = 8) -> str:
    """Telefonica-style code for official barri n. digits=8 mimics the lost leading zero."""
    dd = C.district_of(n)
    tail = n - C.DISTRICT_OFFSET[dd - 1] if scheme == "district_seq" else n
    full = f"08019{dd:02d}{tail:02d}"
    return full[-digits:] if digits == 8 else full


def daily_fixture(pop: pd.DataFrame, months=("2024-01", "2024-02", "2024-03"), days_per_month: int = 4,
                  seed: int = 0, pair_frac: float = 0.35, scale: float = 30.0, scheme: str = "district_seq",
                  drop_zero_rows: bool = False) -> pd.DataFrame:
    """Daily rows in the real layout + helper columns `o_off`/`d_off` (official codes) for ground truth."""
    rng = np.random.default_rng(seed)
    names = (pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
             .assign(n=lambda d: d["neighbourhood_code"].astype(int)).set_index("n")["neighbourhood_name"])
    pairs = np.array([(o, d) for o in range(1, 74) for d in range(1, 74) if o != d])
    frames = []
    for ym in months:
        days = pd.date_range(f"{ym}-01", periods=days_per_month * 7, freq="D")[::7][:days_per_month]
        for day in days:
            for seg in SEGMENTS:
                sel = pairs[rng.random(len(pairs)) < pair_frac]
                trips = rng.poisson(scale * (2.0 if seg == "Residente" else 1.0), len(sel)) * rng.integers(0, 3, len(sel))
                trips = np.where(trips < 15, 0, trips)                     # published as 0 under the threshold
                f = pd.DataFrame({"day": day, "origen": seg, "o_off": sel[:, 0], "d_off": sel[:, 1], "viajes": trips})
                frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    if drop_zero_rows:
        df = df[df["viajes"] > 0].reset_index(drop=True)
    df["day_of_the_week"] = df["day"].dt.dayofweek.map(dict(enumerate(DOW_ES)))
    df["month"] = df["day"].dt.month
    df["municipio_origen"] = df["municipio_destino"] = "08019"
    df["municipio_origen_name"] = df["municipio_destino_name"] = "Barcelona"
    df["barrio_origen"] = df["o_off"].map(lambda n: raw_code(n, scheme))
    df["barrio_destino"] = df["d_off"].map(lambda n: raw_code(n, scheme))
    df["barrio_origen_name"] = df["o_off"].map(names)
    df["barrio_destino_name"] = df["d_off"].map(names)
    return df


def write_zip(df: pd.DataFrame, path, sep: str = ",", encoding: str = "utf-8", day_fmt: str = "iso",
              member: str = "movilidad_barrios.csv", extra: dict | None = None) -> None:
    """Write `df` (real layout) into a zip. `extra` = {member name: bytes} for other files in the archive."""
    out = df[M1_COLUMNS].copy()
    fmt = {"iso": "%Y-%m-%d", "compact": "%Y%m%d", "dmy": "%d/%m/%Y"}[day_fmt]
    out["day"] = pd.to_datetime(out["day"]).dt.strftime(fmt)
    buf = io.BytesIO()
    out.to_csv(buf, sep=sep, index=False, encoding=encoding)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member, buf.getvalue())
        for name, payload in (extra or {}).items():
            zf.writestr(name, payload)


def truth(df: pd.DataFrame) -> pd.DataFrame:
    """Ground-truth monthly aggregate of a fixture (what the aggregator must reproduce)."""
    t = df.assign(ym=df["day"].dt.strftime("%Y-%m"), pos=(df["viajes"] > 0).astype(int))
    return (t.groupby(["ym", "origen", "o_off", "d_off"], as_index=False)
            .agg(viajes=("viajes", "sum"), n_rows=("viajes", "size"), n_pos=("pos", "sum")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pop", default="data/public/Padro_population_by_neighbourhood_2023_2025.csv")
    ap.add_argument("--scheme", choices=C.SCHEMES, default="district_seq")
    ap.add_argument("--sep", default=",")
    args = ap.parse_args()
    pop = pd.read_csv(args.pop, dtype={"neighbourhood_code": str})
    write_zip(daily_fixture(pop, scheme=args.scheme), args.out, sep=args.sep)
    print(f"wrote FAKE data to {args.out}")


def write_tourism_zip(t4: pd.DataFrame, t1: pd.DataFrame, path, sep: str = ",", encoding: str = "utf-8",
                      distractor: bool = True) -> None:
    """Zip with T4 and T1 (named as in the data dictionary) plus, optionally, a T8-like file that must be ignored."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in (("visitantes_unicos_barrio_yearmon.csv", t4), ("visitantes_unicos_municipio_yearmon.csv", t1)):
            buf = io.BytesIO()
            df.to_csv(buf, sep=sep, index=False, encoding=encoding)
            zf.writestr(name, buf.getvalue())
        if distractor:
            d = t4.head(50).assign(pais_Residencia="Francia").drop(columns=["origen"])
            buf = io.BytesIO()
            d.to_csv(buf, sep=sep, index=False, encoding=encoding)
            zf.writestr("visitantes_internacionales_barrio_yearmon.csv", buf.getvalue())
