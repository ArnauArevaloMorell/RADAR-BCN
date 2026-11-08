"""RADAR-BCN | WBS 1.3.2 | Mobility zip (daily, ~880 MB) -> monthly barrio-to-barrio trips (a few MB).

    python aggregate_mobility.py PATH_TO_MOBILITY_ZIP --out data/telefonica/mobility_monthly_od.csv
                                 [--member NAME] [--date-format '%d/%m/%Y'] [--chunksize 2000000]
                                 [--scheme district_seq|last2_official]   # only if the file has no barrio names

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

import codes as C
import telefonica_io as T


def pick_member(members, wanted):
    readable = [m for m in members if m.opener is not None]
    if wanted:
        hit = [m for m in readable if wanted.lower() in m.name.lower()]
        if len(hit) != 1:
            raise SystemExit(f"--member {wanted!r} matches {len(hit)} files: {[m.name for m in readable]}")
        return hit[0]
    cands = []
    for m in readable:
        try:
            sn = T.sniff(m)
        except ValueError:
            continue
        if T.classify(sn).startswith("M1/M3"):
            cands.append((m, sn))
    if not cands:
        raise SystemExit("no file with barrio_origen / barrio_destino / viajes columns; run profile_telefonica.py")
    if len(cands) == 1:
        return cands[0][0]
    # M1 and M3 share a header; M1 is (almost) all barrio->barrio, M3 almost none
    scored = []
    for m, sn in cands:
        with m.open() as fh:
            s = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding, dtype=str, keep_default_na=False, nrows=50_000)
        both = (s[sn.col("barrio_origen")].map(C.normalise_code).notna()
                & s[sn.col("barrio_destino")].map(C.normalise_code).notna()).mean()
        scored.append((both, m))
    scored.sort(key=lambda x: -x[0])
    if scored[0][0] > 0.9 and scored[1][0] < 0.5:
        return scored[0][1]
    raise SystemExit("several files could be the barrio->barrio table; pass --member. Candidates: "
                     + ", ".join(f"{m.name} ({b:.0%} barrio->barrio)" for b, m in scored))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out", default="data/telefonica/mobility_monthly_od.csv")
    ap.add_argument("--pop", default="data/public/Padro_population_by_neighbourhood_2023_2025.csv")
    ap.add_argument("--member", default=None)
    ap.add_argument("--date-format", default=None)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    ap.add_argument("--max-rows", type=int, default=None, help="debug: stop after this many rows")
    ap.add_argument("--scheme", choices=C.SCHEMES, default=None)
    args = ap.parse_args()

    pop = pd.read_csv(args.pop, dtype={"neighbourhood_code": str})
    official = pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
    member = pick_member(T.list_members(args.source), args.member)
    print(f"reading {member.name}", file=sys.stderr)
    res = T.aggregate_mobility(member, chunksize=args.chunksize, date_format=args.date_format,
                               max_rows=args.max_rows, log=T.log_stderr)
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
