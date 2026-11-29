"""RADAR-BCN | New approach (critical periods) | Mobility data -> DAILY barri-to-barri trips by visitor segment.

    python -m data_prep.aggregate_mobility_daily PATH_TO_MOBILITY_ZIP \
        --codemap data/telefonica/mobility_monthly_od_codemap.csv \
        --out data/telefonica/mobility_daily_od.csv.gz

The monthly aggregate (data_prep/aggregate_mobility.py) loses the day, which the critical-period analysis needs (Christmas,
Easter, summer, events, weekday vs weekend).  This script keeps it: one row per (day, origin, destination) with one
column per visitor segment (Internacional, Nacional, Regional, Residente).  It reuses the code map written by
data_prep/aggregate_mobility.py, so run that first (it already ran in Iteration 2).

Memory stays low (one monthly file at a time, in chunks).  Output is ~ tens of MB gzipped.  It is derived from
confidential data: keep it in data/telefonica/ (gitignored, risk R10).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from shared import codes as C
from shared import telefonica_io as T
from data_prep.aggregate_mobility import pick_members

SEGMENTS = ("Internacional", "Nacional", "Regional", "Residente")


def daily_from_member(member, codemap: C.CodeMap, chunksize: int = 2_000_000, log=print) -> pd.DataFrame:
    sn = T.sniff(member)
    need = {k: sn.col(k) for k in ("day", "origen", "barrio_origen", "barrio_destino", "viajes")}
    miss = [k for k, v in need.items() if v is None]
    if miss:
        raise ValueError(f"{member.name}: missing columns {miss}; header is {sn.columns}")
    dtypes = {v: "category" for k, v in need.items() if k != "viajes"}
    dtypes[need["viajes"]] = str
    parts, fmt, t0 = [], None, time.time()
    with member.open() as fh:
        for df in pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, usecols=list(need.values()), dtype=dtypes,
                              keep_default_na=False, chunksize=chunksize):
            if fmt is None:
                fmt = T.detect_day_format(df[need["day"]].cat.categories)
            cats = pd.Series(df[need["day"]].cat.categories.astype(str)).str.strip()
            if fmt == "iso":
                lut = pd.to_datetime(cats.str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
            elif fmt == "compact":
                lut = pd.to_datetime(cats, format="%Y%m%d", errors="coerce")
            else:
                lut = pd.to_datetime(cats.str.slice(0, 10).str.replace("-", "/"), format="%d/%m/%Y", errors="coerce")
            day = pd.Series(lut.to_numpy()[df[need["day"]].cat.codes.to_numpy()])
            o = codemap.apply(df[need["barrio_origen"]].astype(str)).reset_index(drop=True)
            d = codemap.apply(df[need["barrio_destino"]].astype(str)).reset_index(drop=True)
            v = pd.to_numeric(df[need["viajes"]], errors="coerce").fillna(0).reset_index(drop=True)
            seg = df[need["origen"]].astype(str).str.strip().reset_index(drop=True)
            keep = day.notna() & o.notna() & d.notna() & (o != d) & (v > 0)
            if keep.any():
                parts.append(pd.DataFrame({"day": day[keep], "origin": o[keep], "dest": d[keep],
                                           "segment": seg[keep], "viajes": v[keep]})
                             .groupby(["day", "origin", "dest", "segment"], as_index=False)["viajes"].sum())
            log(f"  {len(df):,} rows ({time.time() - t0:,.0f}s)")
    if not parts:
        return pd.DataFrame(columns=["day", "origin", "dest", *SEGMENTS])
    long = pd.concat(parts).groupby(["day", "origin", "dest", "segment"], as_index=False)["viajes"].sum()
    wide = long.pivot_table(index=["day", "origin", "dest"], columns="segment", values="viajes",
                            aggfunc="sum", fill_value=0).reset_index()
    for s in SEGMENTS:
        if s not in wide:
            wide[s] = 0
    return wide[["day", "origin", "dest", *SEGMENTS]]


def load_daily_od(path, segments=("Internacional", "Nacional", "Regional")) -> pd.DataFrame:
    """Daily OD file -> [day, origin, dest, trips] summing the chosen segments."""
    df = pd.read_csv(path, dtype={"origin": str, "dest": str}, parse_dates=["day"])
    df["trips"] = df[list(segments)].sum(axis=1)
    return df.loc[df["trips"] > 0, ["day", "origin", "dest", "trips"]].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--codemap", default="data/telefonica/mobility_monthly_od_codemap.csv")
    ap.add_argument("--out", default="data/telefonica/mobility_daily_od.csv.gz")
    ap.add_argument("--member", default=None)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    args = ap.parse_args()
    if not Path(args.codemap).exists():
        raise SystemExit(f"{args.codemap} not found: run data_prep/aggregate_mobility.py first (it writes the code map)")
    cmap = C.load_codemap(args.codemap)
    members = pick_members(T.list_members(args.source), args.member)
    out = []
    for i, m in enumerate(members, 1):
        print(f"[{i}/{len(members)}] {m.name}", file=sys.stderr, flush=True)
        out.append(daily_from_member(m, cmap, args.chunksize, log=T.log_stderr))
    df = pd.concat(out, ignore_index=True)
    df = df.groupby(["day", "origin", "dest"], as_index=False)[list(SEGMENTS)].sum()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, date_format="%Y-%m-%d")
    days = df["day"].nunique()
    print(f"\nwrote {args.out}: {len(df):,} rows, {days} days ({df['day'].min():%Y-%m-%d} .. {df['day'].max():%Y-%m-%d}), "
          f"{df['dest'].nunique()} destination barris", file=sys.stderr)


if __name__ == "__main__":
    main()
