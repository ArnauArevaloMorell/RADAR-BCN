"""RADAR-BCN | WBS 1.3.1 / 1.3.2 | Reading the Telefonica Smart Steps files without loading them.

The mobility data are DAILY (about 15 GB as 32 monthly folders, or ~880 MB as one zip in the PDF) (barrio x barrio x visitor segment), so it
cannot be read into one DataFrame.  This module streams it in chunks and keeps only what the project
needs: trips per MONTH x visitor segment x origin barrio x destination barrio.

Layout assumptions come from the data dictionary (Smart Steps - Challenge 2026.pdf).  Everything the PDF
does not say (delimiter, encoding, date format, whether the zip holds M1 only or M1+M3, how the 4 code
digits work) is detected from the file or validated against names, and reported - never assumed silently.
Run ``profile_telefonica.py`` first to see what the files really look like.

Confidentiality (risk R10): nothing here prints trip or visitor counts; reports contain structure only.
"""
from __future__ import annotations

import codecs
import gzip
import io
import re
import sys
import time
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, IO, Iterator, Optional

import numpy as np
import pandas as pd

import codes as C

TEXT_SUFFIXES = (".csv", ".csv.gz", ".txt", ".tsv")
SEPARATORS = (",", ";", "\t", "|")
SEGMENTS_VISITOR = ("Internacional", "Nacional", "Regional")     # everyone except 'Residente'
SEGMENTS_ALL = SEGMENTS_VISITOR + ("Residente",)


# --------------------------------------------------------------------------- finding the files
@dataclass
class Member:
    """One tabular file: a loose file, or an entry inside a (possibly nested) zip."""
    name: str
    size: Optional[int]                    # uncompressed bytes when known
    opener: Callable[[], IO[bytes]]

    def open(self) -> IO[bytes]:
        fh = self.opener()
        if self.name.lower().endswith(".gz"):
            return gzip.open(fh, "rb")
        return fh


def _zip_members(zf: zipfile.ZipFile, prefix: str, depth: int) -> Iterator[Member]:
    for info in zf.infolist():
        low = info.filename.lower()
        if info.is_dir() or "__macosx" in low or Path(low).name.startswith("."):
            continue
        full = f"{prefix}{info.filename}"
        if low.endswith(".zip") and depth < 2:
            with zf.open(info) as inner:                     # nested zip: needs a seekable stream
                data = io.BytesIO(inner.read()) if info.file_size < 2_000_000_000 else None
            if data is not None:
                with zipfile.ZipFile(data) as izf:
                    for m in _zip_members(izf, full + "!/", depth + 1):
                        yield Member(m.name, m.size, None) if m.opener is None else _reopen(m, data)
        elif low.endswith(TEXT_SUFFIXES):
            yield Member(full, info.file_size, (lambda z=zf, i=info: z.open(i)))
        else:
            yield Member(full, info.file_size, None)         # listed (e.g. .parquet) but unsupported


def _reopen(m: Member, data: io.BytesIO) -> Member:
    """A member of a zip that lives inside another zip: re-open the inner archive on demand."""
    inner_name = m.name.split("!/")[-1]
    return Member(m.name, m.size, lambda b=data, n=inner_name: zipfile.ZipFile(io.BytesIO(b.getvalue())).open(n))


def list_members(source) -> list[Member]:
    """All files under `source` (a .zip, a folder, or a single csv). Unsupported ones have opener=None."""
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.is_dir():
        out: list[Member] = []
        for f in sorted(p.rglob("*")):
            if f.is_file():
                out += list_members(f)
        return out
    if p.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(p)
        return list(_zip_members(zf, "", 0))
    if str(p).lower().endswith(TEXT_SUFFIXES):
        return [Member(p.name, p.stat().st_size, lambda p=p: open(p, "rb"))]
    return [Member(p.name, p.stat().st_size, None)]


# --------------------------------------------------------------------------- sniffing
def norm_col(c: str) -> str:
    """'Año' -> 'ano', 'pais_Residencia' -> 'pais_residencia', ' day ' -> 'day'."""
    s = unicodedata.normalize("NFKD", str(c).replace("﻿", "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


@dataclass
class Sniff:
    encoding: str
    sep: str
    columns: list                  # original header names, in order
    norm: dict                     # normalised name -> original name

    def col(self, *names: str) -> Optional[str]:
        """Original name of the first of `names` (normalised) that exists in the header."""
        for n in names:
            if n in self.norm:
                return self.norm[n]
        return None


def sniff(member: Member, n_bytes: int = 1 << 16) -> Sniff:
    with member.open() as fh:
        head = fh.read(n_bytes)
    enc = "utf-8-sig"
    try:
        text = codecs.getincrementaldecoder("utf-8-sig")().decode(head, final=False)
    except UnicodeDecodeError:
        enc, text = "latin-1", head.decode("latin-1")
    first = text.splitlines()[0] if text else ""
    sep = max(SEPARATORS, key=lambda s: first.count(s))
    if first.count(sep) == 0:
        raise ValueError(f"{member.name}: cannot find a delimiter in the header line (tried {SEPARATORS!r})")
    cols = [c.strip().strip('"').strip("'") for c in first.split(sep)]
    return Sniff(enc, sep, cols, {norm_col(c): c for c in cols})


def classify(sn: Sniff) -> str:
    """Which table of the data dictionary a file is (from its header only)."""
    n = set(sn.norm)
    if "pernoctaciones" in n:
        return "T3 (pernoctaciones por semana)"
    if "viajes" in n:
        return "M1/M3 (barrio->barrio / barrio<->municipio)" if "barrio_origen" in n else "M2 (municipio->municipio)"
    if "visitantes" in n:
        if "genero" in n or "nivel_renta" in n:
            return "T9 (sociodemografico por barrio)"
        if "pais_residencia" in n:
            return "T8 (internacionales por barrio)"
        if "provincia_residencia" in n:
            return "T7 (nacionales por barrio)"
        if "cod_municipio_residencia" in n or "municipio_residencia" in n:
            return "T6 (regionales por barrio)"
        if "cod_barrio" in n:
            return "T5 (barrio, dia)" if ("date_dt" in n) else "T4 (barrio, mes)"
        return "T2 (municipio, dia)" if "date_dt" in n else "T1 (municipio, mes)"
    return "unknown"


# --------------------------------------------------------------------------- dates
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}")
_COMPACT = re.compile(r"^\d{8}$")
_DMY = re.compile(r"^\d{2}[/-]\d{2}[/-]\d{4}")
_YM_OK = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def detect_day_format(values, explicit: Optional[str] = None) -> str:
    """'iso' (2023-01-31), 'compact' (20230131), 'dmy' (31/01/2023 or 31-01-2023) or 'strptime' (explicit)."""
    vals = [str(v).strip() for v in list(values)[:2000] if str(v).strip() not in ("", "NA", "NaN", "nan", "-")]
    if explicit:
        return "strptime"
    for name, rx in (("iso", _ISO), ("compact", _COMPACT), ("dmy", _DMY)):
        if vals and all(rx.match(v) for v in vals):
            return name
    raise ValueError(f"unrecognised day format (examples: {vals[:3]}); pass --date-format, e.g. '%d.%m.%Y'")


def day_to_ym(days: pd.Series, fmt: str, explicit: Optional[str] = None) -> pd.Series:
    """Day strings -> 'YYYY-MM' (NA where the value is not a valid date)."""
    s = days.astype(str).str.strip()
    if fmt == "iso":
        ym = s.str.slice(0, 7)
    elif fmt == "compact":
        ym = s.str.slice(0, 4) + "-" + s.str.slice(4, 6)
    elif fmt == "dmy":
        ym = s.str.slice(6, 10) + "-" + s.str.slice(3, 5)
    else:
        ym = pd.to_datetime(s, format=explicit, errors="coerce").dt.strftime("%Y-%m")
    return ym.where(ym.str.fullmatch(_YM_OK.pattern), other=None)


def parse_yearmon(df: pd.DataFrame, sn: Sniff) -> pd.Series:
    """Tourism 'ano'/'mes' columns -> 'YYYY-MM'. The PDF says `mes` is YYYYMM; also accepts (ano, 1..12)."""
    mes, ano = sn.col("mes", "anomes", "ano_mes", "yearmon"), sn.col("ano", "anio", "year")
    m = df[mes].astype(str).str.strip()
    if m.str.fullmatch(r"\d{6}").all():
        out = m.str.slice(0, 4) + "-" + m.str.slice(4, 6)
    elif ano is not None and m.str.fullmatch(r"\d{1,2}").all():
        out = df[ano].astype(str).str.strip().str.slice(0, 4) + "-" + m.str.zfill(2)
    else:
        raise ValueError(f"cannot read year-month from columns {mes!r}/{ano!r}; examples: {m.head(3).tolist()}")
    return out.where(out.str.fullmatch(_YM_OK.pattern), other=None)


# --------------------------------------------------------------------------- categorical helpers
def _per_category(col: pd.Series, fn: Callable[[list], list]) -> np.ndarray:
    """Apply `fn` to the (few) categories of a categorical column and broadcast to all rows."""
    cats = list(col.cat.categories)
    lut = np.empty(len(cats) + 1, dtype=object)
    lut[:-1] = fn(cats)
    lut[-1] = None                                   # code -1 (missing)
    return lut[col.cat.codes.to_numpy()]


def _ids(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Object array (None = missing) -> (integer ids with -1 for missing, array of labels)."""
    s = pd.Series(values, dtype=object)
    ids, uniq = pd.factorize(s, use_na_sentinel=True)
    return ids.astype(np.int64), np.asarray(uniq, dtype=object)


# --------------------------------------------------------------------------- mobility aggregation
@dataclass
class MobilityAgg:
    agg: pd.DataFrame                  # ym, segment, origin_raw, dest_raw, viajes, n_rows, n_pos
    names: pd.DataFrame                # code, name  (raw code as read, name as read)
    days: pd.DataFrame                 # ym, n_days  (distinct days present)
    stats: dict = field(default_factory=dict)
    day_keys: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["ym", "day"]))  # distinct (ym, day)


def aggregate_mobility(member: Member, chunksize: int = 2_000_000, date_format: Optional[str] = None,
                       max_rows: Optional[int] = None, log: Callable[[str], None] = print) -> MobilityAgg:
    """Stream one M1-style file to month x segment x origin x destination totals.

    Only rows with a Barcelona barrio at BOTH ends are kept (so an M3-style file adds nothing: its rows
    have '-' for the barrio of the municipality side).  Within-barrio rows are not in M1 by design.
    """
    sn = sniff(member)
    need = {k: sn.col(k) for k in ("day", "origen", "barrio_origen", "barrio_destino", "viajes")}
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise ValueError(f"{member.name}: missing columns {missing}; header is {sn.columns}")
    nm_o, nm_d = sn.col("barrio_origen_name"), sn.col("barrio_destino_name")
    usecols = [v for v in need.values()] + [c for c in (nm_o, nm_d) if c]
    dtypes = {c: "category" for c in usecols if c != need["viajes"]}
    dtypes[need["viajes"]] = str

    st = dict(rows=0, rows_kept=0, rows_bad_date=0, rows_not_barrio_to_barrio=0, viajes_unparsable=0,
              rows_zero=0, rows_same_barrio=0, segments={}, day_format=None, member=member.name,
              encoding=sn.encoding, sep=sn.sep, columns=sn.columns)
    parts: list[pd.DataFrame] = []
    names_parts: list[pd.DataFrame] = []
    days_parts: list[pd.DataFrame] = []
    fmt = None
    t0 = time.time()

    def compact(frames):
        d = pd.concat(frames, ignore_index=True)
        return d.groupby(["ym", "segment", "origin_raw", "dest_raw"], as_index=False, sort=False)[
            ["viajes", "n_rows", "n_pos"]].sum()

    with member.open() as fh:
        reader = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, usecols=usecols, dtype=dtypes,
                             keep_default_na=False, chunksize=chunksize, nrows=max_rows)
        for i, df in enumerate(reader):
            st["rows"] += len(df)
            if fmt is None:
                fmt = detect_day_format(df[need["day"]].cat.categories, date_format)
                st["day_format"] = fmt
            ym = _per_category(df[need["day"]], lambda cs: day_to_ym(pd.Series(cs), fmt, date_format).tolist())
            norm_codes = lambda cs: [C.normalise_code(c) for c in cs]
            o = _per_category(df[need["barrio_origen"]], norm_codes)
            d = _per_category(df[need["barrio_destino"]], norm_codes)
            seg = _per_category(df[need["origen"]], lambda cs: [str(c).strip() for c in cs])
            v = pd.to_numeric(df[need["viajes"]], errors="coerce")
            st["viajes_unparsable"] += int(v.isna().sum())
            v = v.fillna(0).to_numpy(dtype=float)

            ok_date = pd.notna(ym)
            ok_geo = pd.notna(o) & pd.notna(d)
            st["rows_bad_date"] += int((~ok_date).sum())
            st["rows_not_barrio_to_barrio"] += int((ok_date & ~ok_geo).sum())
            keep = ok_date & ok_geo
            st["rows_kept"] += int(keep.sum())
            st["rows_zero"] += int((keep & (v == 0)).sum())
            st["rows_same_barrio"] += int((keep & (o == d)).sum())
            for sname, n in pd.Series(seg[keep]).value_counts().items():
                st["segments"][sname] = st["segments"].get(sname, 0) + int(n)

            if keep.any():
                ym_i, ym_u = _ids(ym[keep])
                sg_i, sg_u = _ids(seg[keep])
                o_i, o_u = _ids(o[keep])
                d_i, d_u = _ids(d[keep])
                kv = v[keep]
                key = ((ym_i * len(sg_u) + sg_i) * len(o_u) + o_i) * len(d_u) + d_i
                uk, inv = np.unique(key, return_inverse=True)
                tot = np.bincount(inv, weights=kv)
                cnt = np.bincount(inv)
                pos = np.bincount(inv, weights=(kv > 0).astype(float))
                di = uk % len(d_u); r = uk // len(d_u)
                oi = r % len(o_u); r //= len(o_u)
                si = r % len(sg_u); yi = r // len(sg_u)
                parts.append(pd.DataFrame({"ym": ym_u[yi], "segment": sg_u[si], "origin_raw": o_u[oi],
                                           "dest_raw": d_u[di], "viajes": tot, "n_rows": cnt, "n_pos": pos}))
                dd = pd.DataFrame({"ym": ym[keep], "day": _per_category(df[need["day"]], lambda cs: [str(c).strip() for c in cs])[keep]})
                days_parts.append(dd.drop_duplicates())
            if nm_o and nm_d:
                for code_c, name_c in ((need["barrio_origen"], nm_o), (need["barrio_destino"], nm_d)):
                    pr = df[[code_c, name_c]].drop_duplicates()
                    pr.columns = ["code", "name"]
                    names_parts.append(pr.astype(str))
            if len(parts) >= 16:
                parts = [compact(parts)]
            if len(days_parts) >= 16:
                days_parts = [pd.concat(days_parts).drop_duplicates()]
            if len(names_parts) >= 16:
                names_parts = [pd.concat(names_parts).drop_duplicates()]
            log(f"  chunk {i + 1}: {st['rows']:,} rows read, {st['rows_kept']:,} kept ({time.time() - t0:,.0f}s)")

    if not parts:
        raise RuntimeError(f"{member.name}: no row has a Barcelona barrio at both ends - is this the right file?")
    agg = compact(parts)
    names = (pd.concat(names_parts).drop_duplicates().reset_index(drop=True)
             if names_parts else pd.DataFrame(columns=["code", "name"]))
    day_keys = pd.concat(days_parts).drop_duplicates().reset_index(drop=True)
    days = day_keys.groupby("ym").size().rename("n_days").reset_index()
    return MobilityAgg(agg=agg, names=names, days=days, stats=st, day_keys=day_keys)


def merge_mobility(parts: list["MobilityAgg"]) -> "MobilityAgg":
    """Combine the results of several files (for example one file per month) as if they had been one file.

    Trip totals add up; the distinct days are united (a day present in two files counts once); counters
    in `stats` add up and any setting that differs between files (delimiter, day format, ...) is listed.
    """
    if not parts:
        raise ValueError("no mobility results to merge")
    if len(parts) == 1:
        return parts[0]
    agg = (pd.concat([p.agg for p in parts], ignore_index=True)
           .groupby(["ym", "segment", "origin_raw", "dest_raw"], as_index=False, sort=False)[["viajes", "n_rows", "n_pos"]].sum())
    names = pd.concat([p.names for p in parts]).drop_duplicates().reset_index(drop=True)
    day_keys = pd.concat([p.day_keys for p in parts]).drop_duplicates().reset_index(drop=True)
    days = day_keys.groupby("ym").size().rename("n_days").reset_index()
    st: dict = {}
    for key in parts[0].stats:
        vals = [p.stats.get(key) for p in parts]
        if key == "segments":
            seg: dict = {}
            for v in vals:
                for k, n in (v or {}).items():
                    seg[k] = seg.get(k, 0) + n
            st[key] = seg
        elif all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in vals):
            st[key] = int(sum(vals))
        elif key == "member":
            st[key] = f"{len(parts)} files: {vals[0]} .. {vals[-1]}"
        elif key == "columns":
            st[key] = vals[0]
        else:
            distinct = list(dict.fromkeys(str(v) for v in vals))
            st[key] = distinct[0] if len(distinct) == 1 else " | ".join(distinct)
    st["n_files"] = len(parts)
    return MobilityAgg(agg=agg, names=names, days=days, stats=st, day_keys=day_keys)


def finalise_mobility(res: MobilityAgg, official: pd.DataFrame, scheme: Optional[str] = None,
                      log: Callable[[str], None] = print) -> tuple[pd.DataFrame, C.CodeMap]:
    """Raw codes -> official 01..73 and month -> Timestamp. Returns (table, code map).

    If the file has no names, pass `scheme` ('district_seq' or 'last2_official') explicitly - it cannot be
    verified, so a warning is attached to the code map.
    """
    if len(res.names):
        cmap = C.build_code_map(res.names, official)
    elif scheme:
        raws = sorted(set(res.agg["origin_raw"]) | set(res.agg["dest_raw"]))
        mapping = {c: C.decode_barrio(c, scheme) for c in raws}
        mapping = {k: v for k, v in mapping.items() if v}
        cmap = C.CodeMap(mapping=mapping, scheme=scheme, agreement={}, n_codes=len(raws),
                         unresolved_codes=[c for c in raws if c not in mapping],
                         missing_official=sorted(set(C.OFFICIAL_CODES) - set(mapping.values())),
                         warnings=[f"no names in the file: reading {scheme!r} could not be verified"])
    else:
        raise ValueError("the file has no barrio names, so the code reading cannot be verified: pass scheme=")
    log(cmap.report())
    C.sanity_check(cmap)
    a = res.agg.copy()
    a["origin"] = a["origin_raw"].map(cmap.mapping)
    a["dest"] = a["dest_raw"].map(cmap.mapping)
    dropped = a["origin"].isna() | a["dest"].isna()
    res.stats["rows_dropped_unmapped_code"] = int(a.loc[dropped, "n_rows"].sum())
    a = a[~dropped]
    a["month"] = pd.to_datetime(a["ym"] + "-01")
    out = (a.groupby(["month", "segment", "origin", "dest"], as_index=False)[["viajes", "n_rows", "n_pos"]].sum()
           .sort_values(["month", "segment", "origin", "dest"]).reset_index(drop=True))
    return out, cmap


def load_monthly_aggregate(path, segments=SEGMENTS_VISITOR) -> pd.DataFrame:
    """The table written by aggregate_mobility.py -> [month, origin, dest, trips] summed over `segments`."""
    df = pd.read_csv(path, dtype={"origin": str, "dest": str}, parse_dates=["month"])
    unknown = set(segments) - set(df["segment"].unique())
    if unknown:
        raise ValueError(f"segments {sorted(unknown)} not in the file (found {sorted(df['segment'].unique())})")
    df = df[df["segment"].isin(segments)]
    out = df.groupby(["month", "origin", "dest"], as_index=False)["viajes"].sum().rename(columns={"viajes": "trips"})
    return out[out["origin"] != out["dest"]].reset_index(drop=True)


def log_stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
