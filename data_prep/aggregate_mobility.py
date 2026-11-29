"""RADAR-BCN | WBS 1.3.2 | Mobility data (daily rows) -> monthly barrio-to-barrio trips (a few MB).

    python -m data_prep.aggregate_mobility PATH --out data/telefonica/mobility_monthly_od.csv
                                 [--member TEXT] [--date-format '%d/%m/%Y'] [--chunksize 2000000]
                                 [--scheme district_seq|last2_official]   # only if the file has no barrio names

PATH is a zip, a folder or a csv.  It can hold ONE barrio-to-barrio file or MANY (for example one per month, as in
output_limite_legal_Movilidad: 2023-01/movilidad_barrios_2023-01_origen.csv, ...).  Every barrio-to-barrio file is read
and the results are added up; the municipality files (movilidad_mun_barrios_*, movilidad_municipios_*) are skipped.
--member TEXT keeps only the files whose name contains TEXT (for example --member movilidad_barrios_).

Streams the file in chunks (memory stays around 1-2 GB), keeps rows with a Barcelona barrio at both ends,
sums trips per month x visitor segment x origin x destination, maps the Telefonica codes to the official
01..73 using the barrio NAMES (and refuses to continue if fewer than 95% of the 73 barris are covered),
and writes four files next to --out:

    <out>                    month, segment, origin, dest, viajes, n_rows, n_pos
    <out stem>_coverage.csv  distinct days present per month (a month missing days understates trips)
    <out stem>_codemap.csv   raw code -> official code (+ names)
    <out stem>_quality.txt   row counts, dropped rows, segment mix, code-map report   (no trip counts)

viajes < 15 is already 0 in the source (daily); n_pos counts the days a pair was above the threshold, so the
censoring of every pair-month stays visible.  The output is derived from confidential data: keep it out of
git (risk R10) - data/telefonica/ is in .gitignore.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from shared import codes as C
from shared import telefonica_io as T


def pick_members(members, wanted):
    """The barrio-to-barrio files to read (one or many), sorted by name."""
    readable = [m for m in members if m.opener is not None]
    if wanted:
        hit = sorted((m for m in readable if wanted.lower() in m.name.lower()), key=lambda m: m.name)
        if not hit:
            raise SystemExit(f"--member {wanted!r} matches no file; files: {[m.name for m in readable][:20]}")
        return hit
    cands = []
    for m in readable:
        try:
            sn = T.sniff(m)
        except ValueError:
            continue
        if T.classify(sn).startswith("M1/M3"):
            cands.append((m, sn))
    if not cands:
        raise SystemExit("no file with barrio_origen / barrio_destino / viajes columns: is this the mobility delivery?")
    if len(cands) == 1:
        return [cands[0][0]]
    # M1 and M3 share a header; M1 is (almost) all barrio->barrio, M3 almost none
    scored = []
    for m, sn in cands:
        with m.open() as fh:
            s = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, dtype=str, keep_default_na=False, nrows=50_000)
        both = (s[sn.col("barrio_origen")].map(C.normalise_code).notna()
                & s[sn.col("barrio_destino")].map(C.normalise_code).notna()).mean()
        scored.append((both, m))
    chosen = sorted((m for b, m in scored if b > 0.9), key=lambda m: m.name)
    rest = [b for b, m in scored if b <= 0.9]
    if chosen and max(rest, default=0) < 0.5:
        return chosen
    raise SystemExit("cannot tell which files are the barrio->barrio table; pass --member TEXT. Candidates: "
                     + ", ".join(f"{m.name} ({b:.0%} barrio->barrio)" for b, m in sorted(scored, key=lambda x: x[1].name)[:30]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out", default="data/telefonica/mobility_monthly_od.csv")
    ap.add_argument("--pop", default="data/public/Padro_population_by_neighbourhood_2023_2025.csv")
    ap.add_argument("--member", default=None, help="only files whose name contains this text")
    ap.add_argument("--date-format", default=None)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    ap.add_argument("--max-rows", type=int, default=None, help="debug: stop after this many rows")
    ap.add_argument("--scheme", choices=C.SCHEMES, default=None)
    args = ap.parse_args()

    pop = pd.read_csv(args.pop, dtype={"neighbourhood_code": str})
    official = pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
    members = pick_members(T.list_members(args.source), args.member)
    print(f"reading {len(members)} file(s): {members[0].name}" + (f" .. {members[-1].name}" if len(members) > 1 else ""),
          file=sys.stderr)
    parts = []
    for i, member in enumerate(members, 1):
        print(f"[{i}/{len(members)}] {member.name}", file=sys.stderr, flush=True)
        parts.append(T.aggregate_mobility(member, chunksize=args.chunksize, date_format=args.date_format,
                                          max_rows=args.max_rows, log=T.log_stderr))
    res = T.merge_mobility(parts)
    table, cmap = T.finalise_mobility(res, official, scheme=args.scheme, log=T.log_stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    stem = out.with_suffix("")
    cov = res.days.assign(days_in_month=lambda d: pd.PeriodIndex(d["ym"], freq="M").days_in_month,
                          complete=lambda d: d["n_days"] == d["days_in_month"])
    cov.to_csv(f"{stem}_coverage.csv", index=False)
    names = (res.names.assign(official=lambda d: d["code"].map(C.normalise_code).map(cmap.mapping))
             .dropna(subset=["official"]).drop_duplicates())
    names.to_csv(f"{stem}_codemap.csv", index=False)

    st = {k: v for k, v in res.stats.items() if k != "columns"}
    lines = ["RADAR-BCN mobility aggregation - quality report (no trip counts)", json.dumps(st, indent=2, default=str),
             "", "code map:", cmap.report(), "",
             f"months in output: {table['month'].min():%Y-%m} .. {table['month'].max():%Y-%m} "
             f"({table['month'].nunique()} months, {table['segment'].nunique()} segments: {sorted(table['segment'].unique())})",
             f"months with missing days: {cov.loc[~cov['complete'], 'ym'].tolist() or 'none'}"]
    Path(f"{stem}_quality.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-3:]), file=sys.stderr)
    print(f"\nwrote {out} ({len(table):,} rows) and 3 companion files", file=sys.stderr)


if __name__ == "__main__":
    main()
