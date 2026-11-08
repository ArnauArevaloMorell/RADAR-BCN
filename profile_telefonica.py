"""RADAR-BCN | Structure-only profile of the Telefonica zips (run this LOCALLY, on the unzipped-or-zipped files).

    python profile_telefonica.py PATH [PATH ...] [--sample-rows 500000] [--count-rows] [--all-files] [--out profile_report.txt]

PATH is a .zip, a folder or a .csv.  The report lists, per file: header, delimiter/encoding, inferred table
(M1..M3, T1..T9), column types, categories of the low-cardinality columns (origen, tipo_visitante, ...),
the format of dates and codes, and how the barrio codes match the official names.  It prints NO trip counts
and NO visitor counts (risk R10: the data are confidential).  Paste the report back to the team/assistant to
adapt the pipeline to the real files.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import codes as C
import telefonica_io as T

CODE_HINTS = ("barrio", "municipio", "cod_")
VALUE_COLS = ("viajes", "visitantes")
DATE_COLS = ("day", "date_dt", "periodo")
MAX_LEVELS = 15


def representative(members):
    """Folders can hold dozens of look-alike files (one per month): keep the first and last of each kind.

    Returns (members to profile, {kind: number of files}); the kind is the file name with its digits blanked.
    """
    groups: dict[str, list] = {}
    for m in members:
        groups.setdefault(re.sub(r"\d+", "#", Path(m.name).name), []).append(m)
    keep = []
    for g in groups.values():
        g = sorted(g, key=lambda m: m.name)
        keep += g if len(g) <= 2 else [g[0], g[-1]]
    return keep, {k: len(v) for k, v in groups.items()}


def count_rows(member: T.Member, block: int = 1 << 24) -> int:
    n = 0
    with member.open() as fh:
        while chunk := fh.read(block):
            n += chunk.count(b"\n")
    return max(n - 1, 0)                                   # minus header


def code_shape(s: pd.Series) -> str:
    s = s.astype(str).str.strip()
    lens = s.str.len().value_counts().sort_index()
    shape = ", ".join(f"len {k}: {v / len(s):.1%}" for k, v in lens.items())
    dash = (s == "-").mean()
    prefix = s.str.slice(0, 5).value_counts().head(3)
    return f"{shape}; '-' {dash:.1%}; first 5 chars (top): " + ", ".join(f"{k} ({v / len(s):.0%})" for k, v in prefix.items())


def profile_member(m: T.Member, nrows: int, do_count: bool, official: pd.DataFrame | None, out) -> None:
    w = lambda s="": print(s, file=out)
    w("=" * 100)
    w(f"FILE  {m.name}   ({'unknown size' if m.size is None else f'{m.size / 1e6:,.1f} MB uncompressed'})")
    if m.opener is None:
        w("  not a text table (e.g. parquet): the pipeline reads csv/csv.gz only - tell the assistant the format")
        return
    sn = T.sniff(m)
    w(f"  encoding={sn.encoding}  delimiter={sn.sep!r}  columns={len(sn.columns)}")
    w(f"  header: {sn.columns}")
    w(f"  looks like: {T.classify(sn)}")
    if do_count:
        w(f"  data rows: {count_rows(m):,}")
    with m.open() as fh:
        df = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, dtype=str, keep_default_na=False, nrows=nrows)
    w(f"  sampled the first {len(df):,} rows (structure below refers to the sample)")
    w()
    for orig in sn.columns:
        n = T.norm_col(orig)
        col = df[orig]
        nunique = col.nunique()
        empty = (col.str.strip() == "").mean()
        na = col.str.strip().str.upper().isin(["NA", "NAN", "NULL", "NONE"]).mean()
        num = pd.to_numeric(col, errors="coerce")
        kind = "numeric" if num.notna().mean() > 0.99 else "text"
        w(f"  - {orig}: {kind}, {nunique:,} distinct in sample, empty {empty:.1%}, 'NA' {na:.1%}")
        if n in VALUE_COLS:
            w(f"      zeros {(num == 0).mean():.1%} (censored under the 15 threshold), unparsable {num.isna().mean():.1%}, "
              f"non-integer {((num % 1) != 0).mean():.1%}   [no magnitudes printed]")
        elif n in DATE_COLS or n.startswith("date"):
            try:
                fmt = T.detect_day_format(col.unique())
                ym = T.day_to_ym(col, fmt)
                w(f"      date format: {fmt}; months in sample: {sorted(ym.dropna().unique())[:3]} ... {sorted(ym.dropna().unique())[-2:]}"
                  f"; {col.nunique()} distinct days")
            except ValueError as e:
                w(f"      date format NOT recognised: {e}")
        elif any(h in n for h in CODE_HINTS) and not n.endswith("name") and not n.endswith("residencia"):
            w(f"      code shape: {code_shape(col)}")
        elif nunique <= MAX_LEVELS:
            share = col.value_counts(normalize=True)
            w("      levels: " + "; ".join(f"{k!r} {v:.1%}" for k, v in share.items()))
        elif n in ("ano", "mes"):
            w(f"      examples: {sorted(col.unique())[:4]} ... {sorted(col.unique())[-2:]}")

    # barrio-code <-> name check (mobility files carry names; tourism files do not)
    bo, bd = sn.col("barrio_origen"), sn.col("barrio_destino")
    no, nd = sn.col("barrio_origen_name"), sn.col("barrio_destino_name")
    if bo and bd:
        ok = df[bo].map(C.normalise_code).notna() & df[bd].map(C.normalise_code).notna()
        w()
        w(f"  rows with a Barcelona barrio at BOTH ends (what the aggregator keeps): {ok.mean():.1%}"
          f"  -> {'looks like M1 (barrio->barrio)' if ok.mean() > 0.9 else 'probably M3 or mixed: not used for the spillover indicator'}")
    if bo and no and official is not None:
        pairs = pd.concat([df[[bo, no]].set_axis(["code", "name"], axis=1),
                           df[[bd, nd]].set_axis(["code", "name"], axis=1)]).drop_duplicates()
        pairs = pairs[pairs["code"].map(C.normalise_code).notna()]
        w("  barrio code <-> official name match (sample only: may miss rare barrios):")
        try:
            cm = C.build_code_map(pairs, official)
            w("    " + cm.report().replace("\n", "\n    "))
        except Exception as e:                              # report, never crash the profile
            w(f"    could not build the map: {e}")
    elif (sn.col("cod_barrio") or bo) and not no:
        w("  no barrio names in this file: codes can only be mapped through the mobility file's code <-> name table")
    w()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--sample-rows", type=int, default=500_000)
    ap.add_argument("--count-rows", action="store_true", help="also count all data rows (reads the whole file once)")
    ap.add_argument("--all-files", action="store_true", help="profile every file (by default only the first and last of look-alike files)")
    ap.add_argument("--pop", default="data/public/Padro_population_by_neighbourhood_2023_2025.csv")
    ap.add_argument("--out", default=None, help="also write the report to this file")
    args = ap.parse_args()

    official = None
    if Path(args.pop).exists():
        p = pd.read_csv(args.pop, dtype={"neighbourhood_code": str})
        official = p[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()

    class Tee:
        def __init__(self, *s): self.s = s
        def write(self, x): [s.write(x) for s in self.s]
        def flush(self): [s.flush() for s in self.s]

    fh = open(args.out, "w", encoding="utf-8") if args.out else None
    out = Tee(sys.stdout, fh) if fh else sys.stdout
    print("RADAR-BCN profile - structure only, no trip or visitor counts", file=out)
    for path in args.paths:
        members = T.list_members(path)
        print(f"\nSOURCE {path}: {len(members)} file(s)", file=out)
        for m in members:
            print(f"  - {m.name} ({'?' if m.size is None else f'{m.size / 1e6:,.1f} MB'})"
                  f"{'' if m.opener else '  [not readable]'}", file=out)
        todo = members
        if not args.all_files:
            todo, kinds = representative(members)
            if len(todo) < len(members):
                print(f"  {len(members)} files of {len(kinds)} kind(s); profiling the first and last of each kind "
                      f"(--all-files for all):", file=out)
                for k, n in kinds.items():
                    print(f"    {n:>4} x {k}", file=out)
        for m in todo:
            profile_member(m, args.sample_rows, args.count_rows, official, out)
    if fh:
        fh.close()
        print(f"\nreport written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
