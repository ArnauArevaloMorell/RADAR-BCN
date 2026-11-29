"""RADAR-BCN | Telefónica tourism tables, daily: T5 (barri x day) and T2 (Barcelona x day) -> clean long tables.

Layout from the data dictionary (Smart Steps - Challenge 2026.pdf, docs/DATA_DICTIONARY.md):
    T5 visitantes_unicos_barrio_date_dt     : date_dt, cod_municipio, desc_municipio, cod_barrio, origen,
                                              tipo_visitante, visitantes
    T2 visitantes_unicos_municipio_date_dt  : date_dt, cod_municipio, desc_municipio, origen, tipo_visitante, visitantes
`visitantes` = UNIQUE visitors.  NA = a segment under 15 people (suppressed, NOT zero).

Rules enforced here:
* NA stays NaN; it is never turned into 0 and never imputed.
* Unique visitors are never summed across days or across barris.  Only the disjoint segments of ONE barri and ONE
  day are added together (a person has one origin and is either tourist or day-tripper).
* The city total comes from T2 (a true municipality-level unique count), never from adding up barris.

T5 has no barri names, so its codes go through the map built from the mobility file (see codes.load_codemap).
The delivery has one file per month, so every file of the table is read and the days are stacked.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from shared import codes as C
from shared import telefonica_io as T

ORIGINS = ("Internacional", "Nacional", "Regional")
TYPES = ("Turista", "Excursionista")
# Regional visitors are always day-trippers, so the segments that can exist per barri and day are 5, not 6
EXPECTED_SEGMENTS = 5
MIN_BARRIOS = 70                       # >= 95% of 73


def _pick(members, prefix: str, wanted: Optional[str]) -> list:
    """All files of one table (T5 or T2), sorted by name; the real delivery has one file per month."""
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
        raise ValueError(f"no {prefix} table found among {len(readable)} files; check the files in data/telefonica/")
    kinds = {m.name.rsplit("/", 1)[-1] for m in hits}
    if len(kinds) > 1:
        raise ValueError(f"several different {prefix}-like files: {sorted(kinds)}; pass member=")
    return sorted(hits, key=lambda m: m.name)


def _read(member) -> tuple[pd.DataFrame, T.Sniff]:
    sn = T.sniff(member)
    with member.open() as fh:
        df = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, dtype=str, keep_default_na=False)
    return df, sn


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
    """One row per (day[, barrio]) with visitors, intl, tourist, completeness."""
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
