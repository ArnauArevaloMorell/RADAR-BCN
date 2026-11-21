"""RADAR-BCN | WBS 1.3.2 | Tourism tables T1 (municipality x month) and T4 (barrio x month) -> clean long tables.

Layout from the data dictionary (Smart Steps - Challenge 2026.pdf):
    T4 visitantes_unicos_barrio_yearmon     : ano, mes (YYYYMM), cod_municipio, desc_municipio, cod_barrio,
                                              origen, tipo_visitante, visitantes
    T1 visitantes_unicos_municipio_yearmon  : ano mes (YYYYMM), cod_municipio, desc_municipio, origen,
                                              tipo_visitante, visitantes
`visitantes` = UNIQUE visitors.  NA = a segment under 15 people (suppressed, NOT zero).

Rules enforced here (Work Plan, requirement Rq10):
* NA stays NaN; it is never turned into 0 and never imputed.
* Unique visitors are never summed across days or across barrios.  Only the disjoint segments of ONE barrio
  and ONE month are added together (a person has one origin and is either tourist or day-tripper that month).
* The city total comes from T1 (a true municipality-level unique count), never from adding up barrios.

T4 has no barrio names, so its codes go through the map built from the mobility file (see codes.load_codemap).
The real delivery is one file per month (output_limite_legal/YYYYMM/visitantes_unicos_barrio_yearmon.csv, ...), so
every file of the table is read and the months are stacked.  A (month, barrio, origen, tipo) that appears twice
is an error, never summed.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import codes as C
import telefonica_io as T

ORIGINS = ("Internacional", "Nacional", "Regional")
TYPES = ("Turista", "Excursionista")
# Regional visitors are always day-trippers, so the segments that can exist per barrio-month are 5, not 6
EXPECTED_SEGMENTS = 5
MIN_BARRIOS = 70                       # >= 95% of 73


def _pick(members, prefix: str, wanted: Optional[str]) -> list:
    """All files of one table (T4 or T1), sorted by name; the real delivery has one file per month."""
    readable = [m for m in members if m.opener is not None]
    if wanted:
        hit = sorted((m for m in readable if wanted.lower() in m.name.lower()), key=lambda m: m.name)
        if not hit:
            raise ValueError(f"member {wanted!r} matches no file: {[m.name for m in readable][:20]}")
        return hit
    hits = []
    for m in readable:
        try:
            if T.classify(T.sniff(m)).startswith(prefix):
                hits.append(m)
        except ValueError:
            continue
    if not hits:
        raise ValueError(f"no {prefix} table found among {len(readable)} files; run profile_telefonica.py")
    kinds = {m.name.rsplit("/", 1)[-1] for m in hits}
    if len(kinds) > 1:
        raise ValueError(f"several different {prefix}-like files: {sorted(kinds)}; pass member=")
    return sorted(hits, key=lambda m: m.name)


def _read(member) -> tuple[pd.DataFrame, T.Sniff]:
    sn = T.sniff(member)
    with member.open() as fh:
        df = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, dtype=str, keep_default_na=False)
    return df, sn


def _standardise(df: pd.DataFrame, sn: T.Sniff) -> pd.DataFrame:
    need = {k: sn.col(k) for k in ("origen", "tipo_visitante", "visitantes", "cod_municipio")}
    miss = [k for k, v in need.items() if v is None]
    if miss:
        raise ValueError(f"missing columns {miss}; header is {sn.columns}")
    out = pd.DataFrame({
        "ym": T.parse_yearmon(df, sn),
        "muni": pd.to_numeric(df[need["cod_municipio"]], errors="coerce"),
        "origen": df[need["origen"]].str.strip(),
        "tipo": df[need["tipo_visitante"]].str.strip(),
        "visitors": pd.to_numeric(df[need["visitantes"]], errors="coerce"),   # 'NA' / '' -> NaN (suppressed)
    })
    cb = sn.col("cod_barrio")
    if cb:
        out["raw_barrio"] = df[cb]
    out = out[out["muni"] == 8019].drop(columns="muni")                      # Barcelona only
    out = out[out["ym"].notna()].copy()
    out["month"] = pd.to_datetime(out["ym"] + "-01")
    return out.drop(columns="ym")


def load_barrio_month(source, codemap: C.CodeMap, member: Optional[str] = None) -> pd.DataFrame:
    """T4 -> [month, barrio, origen, tipo, visitors]; visitors is NaN where the source says NA."""
    out = pd.concat([_standardise(*_read(m)) for m in _pick(T.list_members(source), "T4", member)], ignore_index=True)
    if "raw_barrio" not in out:
        raise ValueError("no cod_barrio column: this is not T4")
    out["barrio"] = codemap.apply(out["raw_barrio"])
    dropped = out["barrio"].isna()
    seen = out.loc[~dropped, "barrio"].nunique()
    if seen < MIN_BARRIOS:
        raise RuntimeError(f"only {seen} of 73 barris could be mapped from cod_barrio (need >= {MIN_BARRIOS}); "
                           f"unmapped share of rows {dropped.mean():.1%}. Compare the code format in the T4 "
                           f"section of the profile with the mobility codes (risk R3).")
    out = out[~dropped].drop(columns="raw_barrio")
    dup = out.duplicated(["month", "barrio", "origen", "tipo"], keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicated (month, barrio, origen, tipo) rows in T4: summing would "
                         f"break the unique-visitor rule; check the file")
    return out[["month", "barrio", "origen", "tipo", "visitors"]].reset_index(drop=True)


def load_city_month(source, member: Optional[str] = None) -> pd.DataFrame:
    """T1 -> [month, origen, tipo, visitors] for Barcelona (true municipality-level unique visitors)."""
    out = pd.concat([_standardise(*_read(m)) for m in _pick(T.list_members(source), "T1", member)], ignore_index=True)
    dup = out.duplicated(["month", "origen", "tipo"], keep=False)
    if dup.any():
        raise ValueError("duplicated (month, origen, tipo) rows in T1")
    return out[["month", "origen", "tipo", "visitors"]].reset_index(drop=True)


def segment_totals(tv: pd.DataFrame, by: str = "barrio") -> pd.DataFrame:
    """One row per (month, area): visitors summed over the disjoint segments of that area and month.

    Columns: visitors, intl, tourist (visitors in those segments), n_segments_ok, completeness.
    NaN segments are skipped, so `visitors` is a LOWER BOUND when completeness < 1.
    """
    keys = ["month"] if by == "city" else ["month", by]
    ok = tv.dropna(subset=["visitors"])
    g = ok.groupby(keys)
    tot = g["visitors"].sum().rename("visitors")
    intl = ok[ok["origen"] == "Internacional"].groupby(keys)["visitors"].sum().rename("intl")
    tour = ok[ok["tipo"] == "Turista"].groupby(keys)["visitors"].sum().rename("tourist")
    nseg = g.size().rename("n_segments_ok")
    out = pd.concat([tot, intl, tour, nseg], axis=1).fillna({"intl": 0, "tourist": 0}).reset_index()
    out["completeness"] = (out["n_segments_ok"] / EXPECTED_SEGMENTS).clip(upper=1.0)
    return out


# --------------------------------------------------------------------------- daily tables (T5 barri x day, T2 city x day)
def _standardise_day(df: pd.DataFrame, sn: T.Sniff) -> pd.DataFrame:
    """T5/T2 rows -> [day, origen, tipo, visitors (+ raw_barrio)] for Barcelona. The day column is `date_dt`."""
    need = {k: sn.col(k) for k in ("origen", "tipo_visitante", "visitantes", "cod_municipio")}
    dcol = sn.col("date_dt", "day", "fecha", "date")
    miss = [k for k, v in need.items() if v is None] + ([] if dcol else ["date_dt"])
    if miss:
        raise ValueError(f"missing columns {miss}; header is {sn.columns}")
    raw_day = df[dcol].astype(str).str.strip()
    fmt = T.detect_day_format(raw_day.unique(), None)
    if fmt == "iso":
        day = pd.to_datetime(raw_day.str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    elif fmt == "compact":
        day = pd.to_datetime(raw_day, format="%Y%m%d", errors="coerce")
    else:
        day = pd.to_datetime(raw_day.str.slice(0, 10).str.replace("-", "/"), format="%d/%m/%Y", errors="coerce")
    out = pd.DataFrame({
        "day": day,
        "muni": pd.to_numeric(df[need["cod_municipio"]], errors="coerce"),
        "origen": df[need["origen"]].str.strip(),
        "tipo": df[need["tipo_visitante"]].str.strip(),
        "visitors": pd.to_numeric(df[need["visitantes"]], errors="coerce"),
    })
    cb = sn.col("cod_barrio")
    if cb:
        out["raw_barrio"] = df[cb]
    out = out[(out["muni"] == 8019) & out["day"].notna()].drop(columns="muni")
    return out


def load_barrio_day(source, codemap: C.CodeMap, member: Optional[str] = None) -> pd.DataFrame:
    """T5 -> [day, barrio, origen, tipo, visitors]; visitors is NaN where the source says NA (< 15 people)."""
    out = pd.concat([_standardise_day(*_read(m)) for m in _pick(T.list_members(source), "T5", member)],
                    ignore_index=True)
    if "raw_barrio" not in out:
        raise ValueError("no cod_barrio column: this is not T5")
    out["barrio"] = codemap.apply(out["raw_barrio"])
    dropped = out["barrio"].isna()
    if out.loc[~dropped, "barrio"].nunique() < MIN_BARRIOS:
        raise RuntimeError("fewer than 70 barris mapped from T5 cod_barrio (risk R3): compare with the T4 codes")
    out = out[~dropped].drop(columns="raw_barrio")
    out = out.groupby(["day", "barrio", "origen", "tipo"], as_index=False)["visitors"].sum(min_count=1)
    return out[["day", "barrio", "origen", "tipo", "visitors"]]


def load_city_day(source, member: Optional[str] = None) -> pd.DataFrame:
    """T2 -> [day, origen, tipo, visitors] for Barcelona (municipality-level unique visitors per day)."""
    out = pd.concat([_standardise_day(*_read(m)) for m in _pick(T.list_members(source), "T2", member)],
                    ignore_index=True)
    out = out.groupby(["day", "origen", "tipo"], as_index=False)["visitors"].sum(min_count=1)
    return out[["day", "origen", "tipo", "visitors"]]


def day_totals(td: pd.DataFrame, by: str = "barrio", expected_segments: Optional[int] = None) -> pd.DataFrame:
    """Daily version of segment_totals: one row per (day[, barrio]) with visitors, intl, tourist, completeness."""
    keys = ["day"] if by == "city" else ["day", by]
    ok = td.dropna(subset=["visitors"])
    g = ok.groupby(keys)
    out = pd.concat([g["visitors"].sum().rename("visitors"),
                     ok[ok["origen"] == "Internacional"].groupby(keys)["visitors"].sum().rename("intl"),
                     ok[ok["tipo"] == "Turista"].groupby(keys)["visitors"].sum().rename("tourist"),
                     g.size().rename("n_segments_ok")], axis=1).fillna({"intl": 0, "tourist": 0})
    exp = expected_segments or min(EXPECTED_SEGMENTS, td[["origen", "tipo"]].drop_duplicates().shape[0])
    out["completeness"] = out["n_segments_ok"] / exp
    return out.reset_index()
