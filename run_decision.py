"""RADAR-BCN | Which visitors count? One command, four definitions, one decision sheet.

    python run_decision.py --check            # are the input files in place? (seconds, reads nothing confidential)
    python run_decision.py                    # real data, locally only (risk R10); ~4 x the time of run_periods.py
    python run_decision.py --mode synthetic   # FAKE data, checks the code end to end (~1 min)

Runs run_periods.py once per visitor definition (all | no_regional | international | overnight), then applies the
criteria fixed in decision_criteria.json BEFORE any real run, using 2023-2024 only. The 2025 signal check is shown
for every definition but never used to choose (that would be tuning on the test year).

Writes outputs/<mode>/decision/DECISION_SHEET.md (read first) and decision.json: percentages, ranks and hit counts
only, no visitor or trip counts. The four full runs are in outputs/<mode>/decision/periods_<definition>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CRITERIA = ROOT / "decision_criteria.json"


def log(m=""):
    print(m, flush=True)


# ------------------------------------------------------------------ inputs
def check_inputs(cfg_path="periods_config.json") -> list[str]:
    """Missing inputs for a real run, each with the command that makes it. Reads only file names."""
    paths = json.loads((ROOT / cfg_path).read_text(encoding="utf-8"))["paths"]
    fix = {
        "tourism_zip": "copy the Telefonica tourism zip (output_limite_legal_turismo_v2.zip) into data/telefonica/",
        "codemap": "python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv",
        "population": "shipped in the repo: run from the repo folder",
    }
    miss = [f"{k}: {paths[k]}\n      -> {fix[k]}" for k in ("tourism_zip", "codemap", "population")
            if not (ROOT / paths[k]).exists()]
    return miss


# ------------------------------------------------------------------ criteria
def evaluate(run_dir: Path, crit: dict) -> dict:
    """Apply the fixed criteria to one run_periods.py output folder."""
    tab = run_dir / "tables"
    years = set(crit["selection_years"])
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    out = {"visitors": summ["visitors"], "data": summ["data"]}

    c1 = crit["criteria"]["C1_tourist_peaks_visible"]
    wc = pd.read_csv(tab / "windows_city.csv")
    w = wc[wc["key"].isin(c1["windows"]) & wc["year"].isin(years)].copy()
    w["pct"] = (np.exp(w["uplift"]) - 1) * 100
    out["C1_windows"] = {r["window"]: round(float(r["pct"]), 1) for _, r in w.sort_values("window").iterrows()}
    out["C1"] = bool(len(w)) and bool((w["pct"] > c1["min_uplift_pct"]).all())

    c2 = crit["criteria"]["C2_events_visible"]
    es = pd.read_csv(tab / "event_sanity.csv", dtype={"barri": str})
    e = es[es["key"].isin(c2["events"]) & es["year"].isin(years)]
    out["C2_windows"] = {f"{r['key']}_{r['year']}": int(r["rank_of_73"]) for _, r in e.iterrows()}
    out["C2"] = int((e["rank_of_73"] <= c2["max_rank"]).sum()) >= c2["min_windows"]

    c3 = crit["criteria"]["C3_enough_data"]
    share = float(summ["data"]["barri_days_all_segments_share"])
    out["C3_complete_share"] = round(share, 3)
    out["C3"] = share >= c3["min_complete_share"]

    sig = tab / "signal_check.csv"
    if sig.exists():
        s = pd.read_csv(sig)
        out["signal_2025"] = [{"method": r["method"], "hits": int(r["hits"]), "k": int(r["k"]),
                               "chance": round(float(r["chance_hits"]), 1), "p": round(float(r["p_value"]), 2),
                               "spearman": round(float(r["spearman_vs_outcome"]), 2)} for _, r in s.iterrows()]
    mix = tab / "city_visitor_mix_by_window.csv"
    if mix.exists():
        out["city_mix"] = pd.read_csv(mix).to_dict(orient="records")
    return out


def choose(results: dict, crit: dict) -> tuple[str | None, str]:
    for d in crit["preference_order"]:
        r = results.get(d)
        if r and r["C1"] and r["C2"] and r["C3"]:
            return d, f"`{d}` is the first definition in the fixed preference order that passes C1, C2 and C3."
    return None, "No definition passes C1, C2 and C3. Nothing is chosen: take this sheet to the mentor."


# ------------------------------------------------------------------ sheet
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def sheet(results: dict, crit: dict, chosen, why: str, mode: str, crit_hash: str, crit_clean) -> str:
    ok = lambda b: "pass" if b else "FAIL"
    L = [f"# Which visitors count · decision sheet ({mode} data)", ""]
    if mode == "synthetic":
        L += ["> **SYNTHETIC DATA. The generator plants the answer; nothing below is a finding.**", ""]
    L += [f"Criteria: `decision_criteria.json` fixed on {crit['fixed_on']} (sha256 {crit_hash[:12]}"
          + ("" if crit_clean is None else ", unchanged since the last commit" if crit_clean else
             ", **not committed, or MODIFIED since the last commit: record why in the Follow-up Register**") + "). Selection uses "
          + " and ".join(map(str, crit["selection_years"])) + " only.", "",
          f"## Decision: {'`' + chosen + '`' if chosen else 'none'}", "", why, ""]
    rows = []
    for d in crit["definitions"]:
        r = results.get(d)
        if not r:
            rows.append({"visitors": d, "C1 tourist peaks": "not run", "C2 events": "", "C3 data": ""})
            continue
        rows.append({"visitors": d,
                     "C1 tourist peaks": ok(r["C1"]) + " (" + ", ".join(f"{k} {v:+.0f}%" for k, v in r["C1_windows"].items()) + ")",
                     "C2 events": ok(r["C2"]) + " (ranks " + ", ".join(f"{k} {v}" for k, v in r["C2_windows"].items()) + ")",
                     "C3 data": ok(r["C3"]) + f" ({r['C3_complete_share']:.0%} complete)"})
    L += ["## Criteria by definition", "", md_table(pd.DataFrame(rows)), "",
          "- **C1** city visitors per resident in Easter and summer vs weekday-matched ordinary days (must be above).",
          f"- **C2** rank of the host barri (of 73) for Primavera Sound and the Festa de Gràcia; top "
          f"{crit['criteria']['C2_events_visible']['max_rank']} in at least {crit['criteria']['C2_events_visible']['min_windows']} windows.",
          f"- **C3** barri-days with every kept segment present (cells under 15 are suppressed); at least "
          f"{crit['criteria']['C3_enough_data']['min_complete_share']:.0%}.", ""]
    a = results.get("all", {})
    if a.get("city_mix"):
        m = pd.DataFrame(a["city_mix"])
        m = m[m["window"].str.match(r"(easter|summer|christmas)_")]
        L += ["## Why Pol's first run looked wrong: who is in the city (all visitors, %)", "",
              "If the Regional share (mostly commuters) drops in holidays, a measure that counts them falls when tourism peaks.", "",
              md_table(m), ""]
    L += ["## 2025 signal check (reported, NOT used to choose)", "",
          "Does growth in the critical windows 2023→24 anticipate growth 2024→25 better than chance and than the "
          "current peak level? Precision@k with the chance level and a permutation p-value.", ""]
    srows = []
    for d in crit["definitions"]:
        for s in results.get(d, {}).get("signal_2025", []):
            srows.append({"visitors": d, **s})
    L += [md_table(pd.DataFrame(srows)) if srows else "not run", ""]
    L += ["## Data quality by definition", "",
          md_table(pd.DataFrame([{"visitors": d, **{k: results[d]["data"][k] for k in
                                  ("first_day", "last_day", "days", "segments_suppressed_share", "barri_days_all_segments_share")}}
                                 for d in crit["definitions"] if d in results]).round(3)), "",
          "Counts in this sheet are days, barris and hits only; no visitor or trip counts. It is still derived from "
          "confidential data: share it only as the team agreed (risk R10).", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--check", action="store_true", help="only check that the input files are in place")
    ap.add_argument("--only", nargs="*", default=None, help="run only these definitions (default: all four)")
    ap.add_argument("--reuse", action="store_true", help="reuse finished runs in the output folder instead of re-running")
    args = ap.parse_args()
    crit_bytes = CRITERIA.read_bytes()
    crit, crit_hash = json.loads(crit_bytes), hashlib.sha256(crit_bytes).hexdigest()
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", CRITERIA.name], cwd=ROOT,
                                 capture_output=True).returncode == 0
        crit_clean = tracked and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", CRITERIA.name],
                                                cwd=ROOT).returncode == 0
    except OSError:
        crit_clean = None

    if args.mode == "real" or args.check:
        miss = check_inputs()
        if miss:
            log("Missing input files for the real run:\n  " + "\n  ".join(miss)); sys.exit(1)
        log("Inputs in place: tourism zip, code map, population.")
        if args.check:
            return

    out = ROOT / "outputs" / args.mode / "decision"
    out.mkdir(parents=True, exist_ok=True)
    t0, results = time.time(), {}
    defs = args.only or crit["definitions"]
    for i, d in enumerate(defs, 1):
        run_dir = out / f"periods_{d}"
        if not (args.reuse and (run_dir / "summary.json").exists()):
            log(f"[{i}/{len(defs)}] visitors = {d}")
            r = subprocess.run([sys.executable, str(ROOT / "run_periods.py"), "--mode", args.mode, "--visitors", d,
                                "--out", str(run_dir)], cwd=ROOT)
            if r.returncode != 0:
                log(f"    run for visitors = {d} failed (exit {r.returncode}); see the output above"); continue
        results[d] = evaluate(run_dir, crit)

    chosen, why = choose(results, crit)
    (out / "DECISION_SHEET.md").write_text(sheet(results, crit, chosen, why, args.mode, crit_hash, crit_clean), encoding="utf-8")
    (out / "decision.json").write_text(json.dumps({"mode": args.mode, "chosen": chosen, "why": why,
                                                   "criteria_sha256": crit_hash, "criteria_unchanged": crit_clean,
                                                   "results": results}, indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    log(f"\nDone in {time.time() - t0:.0f} s. Decision: {chosen or 'none'}. Read {out / 'DECISION_SHEET.md'}")
    if args.mode == "real":
        log("Derived from confidential Telefonica data: share it only as the team agreed (risk R10).")


if __name__ == "__main__":
    main()
