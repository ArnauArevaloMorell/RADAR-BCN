"""RADAR-BCN | The whole pipeline in one command: forecasts, events, impact, dashboard and report.

    python -m pipeline                     # real data (local only, risk R10): about 8-10 minutes
    python -m pipeline --mode synthetic    # FAKE data, checks everything end to end
    python -m pipeline --only v3,report    # some steps only (names below)

Steps, in order (each reads the outputs of the earlier ones):
    v1        forecast/run_v1.py --exclude-unverified   peak forecast, alerts, sealed file (seal 2)
    v2        forecast/run_v2.py --exclude-unverified   model v2 + coverage
    v3        forecast/run_v3.py                        weekly probabilistic forecast; the dashboard's forecast if better than v2
    events    events/run.py                             what each event really adds (placebo tests)
    people    people/run.py                             who makes the crowd: residents, visitors, tourists (needs daily mobility)
    impact    impact/run.py                             IRIS complaints (skipped if the IRIS table is missing)
    dashboard dashboard/build.py                        outputs/<mode>/dashboard/RADAR-BCN.html
    report    dashboard/report.py                       outputs/<mode>/report/RADAR-BCN_report.html
Nothing is sealed here: sealing stays a deliberate, separate command. Stops at the first step that fails.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [("v1", ["-m", "forecast.run_v1", "--exclude-unverified"]), ("v2", ["-m", "forecast.run_v2", "--exclude-unverified"]),
         ("v3", ["-m", "forecast.run_v3"]), ("events", ["-m", "events.run"]), ("people", ["-m", "people.run"]), ("impact", ["-m", "impact.run"]),
         ("dashboard", ["-m", "dashboard.build"]), ("report", ["-m", "dashboard.report"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--only", default="", help="comma-separated step names")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    unknown = only - {n for n, _ in STEPS}
    if unknown:
        sys.exit(f"Unknown steps: {', '.join(sorted(unknown))}")
    t0 = time.time()
    for name, cmd in STEPS:
        if only and name not in only:
            continue
        if name == "people" and args.mode == "real" and not (ROOT / "data" / "telefonica" / "mobility_daily_od.csv.gz").exists():
            print("== people: skipped (no data/telefonica/mobility_daily_od.csv.gz: see docs/RUN_REAL_DATA.md)", flush=True)
            continue
        if name == "impact" and args.mode == "real" and not (ROOT / "data" / "public" / "open" / "iris_barri_day.csv.gz").exists():
            print("== impact: skipped (no IRIS table)", flush=True)
            continue
        full = [sys.executable, "-W", "ignore"] + cmd + (["--mode", "synthetic"] if args.mode == "synthetic" else [])
        print(f"== {name}: python {' '.join(cmd)}", flush=True)
        t1 = time.time()
        r = subprocess.run(full, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"Step {name} failed (exit {r.returncode}). Fix it and rerun with --only {name},...")
        print(f"   done in {time.time() - t1:.0f} s", flush=True)
    print(f"\nAll done in {time.time() - t0:.0f} s.\n  The dashboard (the product): open outputs/{args.mode}/dashboard/RADAR-BCN.html\n"
          f"  Optional, a written report generated from the same results: outputs/{args.mode}/report/RADAR-BCN_report.html")
    if args.mode == "real":
        print("Derived from confidential Telefonica data: share only as agreed (risk R10).")


if __name__ == "__main__":
    main()
