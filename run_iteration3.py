"""RADAR-BCN | Iteration 3 in one command (WBS 1.4.1 - 1.4.10).

    python run_iteration3.py                      # real data (locally only, risk R10)
    python run_iteration3.py --mode synthetic     # fake data, to check the code end to end (~3 min)

What it does, in this order:
  1. loads the integrated dataset (mobility aggregate + code map + tourism zip + population) and prints its quality
  2. weight check inside 2023-2024 (Follow-up Register R2); never reads 2025
  3. STOPS if the team decisions in iteration3_config.json are not confirmed ("decisions_confirmed": true), so the
     hit rule, saturated set, visitor segments and weights are fixed before anyone sees the 2025 result
  4. 2025 validation against the baseline (1.4.7), with sensitivity runs and the missing-days check (issue I17)
  5. risk ranking (1.4.8), risk levels + map, clusters (1.4.9), profile sheets (1.4.10)
  6. writes outputs/<mode>/iteration3/ and a results bundle (aggregated tables and figures, no trip or visitor
     counts): outputs/<mode>/iteration3/Team101C.Iteration3Results.v0.1.zip

Real outputs stay in outputs/real/ (gitignored). Everything in them is derived from confidential data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

import eti as E
import iteration3 as X
import outlook as O
import pipeline as P
import riskmap as RM


def log(msg=""):
    print(msg, flush=True)


def fmt_codes(codes, names):
    return ", ".join(f"{names.get(c, c)} ({c})" for c in codes)


def write_summary_md(s: dict, path: Path):
    v, wc, obj = s["validation"], s["weight_check"], s["objectives"]
    L = [f"# RADAR-BCN Iteration 3 results ({s['mode']} data) · v{X.VERSION}", ""]
    if s["mode"] == "synthetic":
        L += ["> **SYNTHETIC DATA. The generator plants the answer; nothing below is a finding.**", ""]
    if s.get("lock", {}).get("changed_after_first_run"):
        L += [f"> **WARNING:** {s['lock']['warning']}", ""]
    L += ["## Decisions used (fixed before the 2025 result)", "",
          f"- hit rule: `{s['decisions']['hit_rule']}`, k = {s['decisions']['k']}",
          f"- mobility segments: {', '.join(s['decisions']['segments'])}",
          f"- saturated set: `{json.dumps(s['decisions']['saturated'])}`",
          f"- weights: `{json.dumps(s['decisions']['weights'])}`; risk cuts {s['decisions']['risk_cuts']}",
          f"- confirmed: {s['confirmed']} ({s.get('decided_on') or 'date not recorded'}; {s.get('decided_with') or 'with: not recorded'})",
          f"- decisions hash: `{s['decisions_hash']}`", "",
          "## Data quality", ""] + [f"- {k}: {val}" for k, val in s["data_quality"].items()] + [
          "", "## Saturated set (2023-2024)", "", fmt_codes(s["saturated"], s["_names"]), "",
          "## Weight check inside 2023-2024 (FUR R2)", "",
          f"Train Jan-Jun 2024, test Jul-Dec 2024. Index {wc['index_hits']}/{s['decisions']['k']} hits, baseline "
          f"{wc['baseline_hits']}, chance {wc['chance_hits']:.1f} (universe {wc['universe']} barris).", "",
          "## 2025 validation (WBS 1.4.7)", "",
          f"Universe: {v['universe']} barris; chance would put {v['chance_hits']:.1f} hits in a random top {s['decisions']['k']}.",
          f"- **Index: {v['index_hits']} hits ({v['index_precision']:.0%}); baseline: {v['baseline_hits']} hits "
          f"({v['baseline_precision']:.0%}) -> objective 5 {'MET' if obj['objective_5_met'] else 'NOT met'}**",
          f"- Spearman with 2025 relative growth: index {v['index_spearman']:.2f}, baseline {v['baseline_spearman']:.2f}",
          f"- One hit = {100 // s['decisions']['k']} points of precision; a 1-2 hit gap is within noise.", "",
          "## Charter objectives the run can check", "",
          f"- 1: flagged emerging barris outside Ciutat Vella: {len(obj['objective_1_flagged_outside_ciutat_vella'])} (needs >= 5; "
          "close to guaranteed by construction because 'at risk' is a rank cut)",
          f"- 2: flagged emerging barris with real 2025 growth not in the 2024 top-10 pressure: "
          f"{len(obj['objective_2_hits_not_in_top10_pressure'])} (needs >= 3): {fmt_codes(obj['objective_2_hits_not_in_top10_pressure'], s['_names'])}",
          f"- 4: coverage {obj['objective_4_coverage']:.0%} (needs >= 95%)",
          f"- 5: see validation above", "",
          "## Sensitivity (reported, never used to choose)", "", s["_sens_md"], "",
          "## Missing mobility days (issue I17)", ""]
    i17 = s["i17"]
    if i17.get("run"):
        L += [f"Months with a day missing: {', '.join(i17['months_with_missing_days']) or 'none'}. Scaling those months to a "
              f"full month changes spillover_z by at most {i17['max_abs_change_spillover_z']:.2g}; saturated set unchanged: "
              f"{i17['saturated_set_unchanged']}; emerging top {i17['k']} overlap {i17['emerging_top_k_overlap']}/{i17['k']}; "
              f"validation unchanged: {i17['validation_unchanged']}."]
    else:
        L += [f"Not run: {i17.get('reason')}"]
    L += ["", "## Risk ranking (WBS 1.4.8): top emerging barris", "", s["_top_md"], "",
          "Risk levels: " + ", ".join(f"{k} {n}" for k, n in s["risk_level_counts"].items()), "",
          "## Clusters (WBS 1.4.9)", ""]
    cq = s["clusters"]
    L += [f"k = {cq['k']}, silhouette {cq['silhouette']:.2f}, bootstrap stability (ARI) {cq['stability_ari']:.2f}: {cq['verdict']}", "",
          s["_cl_md"]] if "k" in cq else [f"Not computed: {cq.get('error')}"]
    L += ["", f"## Profile sheets (WBS 1.4.10): {s['profiles']['n']} barris in profile_sheets.pdf", "",
          "## Notes", ""] + [f"- {n}" for n in s["notes"]]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--config", default="iteration3_config.json")
    ap.add_argument("--out", default=None, help="output folder (default outputs/<mode>/iteration3)")
    ap.add_argument("--skip-sensitivity", action="store_true", help="faster run without the sensitivity scenarios")
    args = ap.parse_args()
    t0 = time.time()

    cfg = X.load_config(args.config)
    out_dir = Path(args.out or f"outputs/{args.mode}/iteration3")
    fig_dir, tab_dir = out_dir / "figures", out_dir / "tables"
    for d in (fig_dir, tab_dir):
        d.mkdir(parents=True, exist_ok=True)

    log(f"RADAR-BCN Iteration 3 · mode={args.mode} · config={args.config} · decisions {X.decisions_hash(cfg)}")
    log("[1/6] loading the integrated dataset")
    try:
        inp = X.load_inputs(cfg, args.mode, workdir=out_dir / "_inputs")
    except FileNotFoundError as e:
        log(str(e))
        log("\nOn the real data, first run (see README):\n  python aggregate_mobility.py PATH_TO_MOBILITY "
            "--out data/telefonica/mobility_monthly_od.csv\n  and copy the tourism zip to data/telefonica/ "
            "(or set paths.tourism_zip in the config).")
        sys.exit(1)
    names = inp.names
    dq = X.data_quality(inp, cfg["segments"])
    for k, v in dq.items():
        log(f"    {k}: {v}")
    (tab_dir / "data_quality.json").write_text(json.dumps(X.to_jsonable(dq), indent=2), encoding="utf-8")

    log("[2/6] weight check inside 2023-2024 (no 2025 data is read)")
    wc = X.run_weight_check(inp, cfg)
    wct = wc["result"]["table"]
    wct.to_csv(tab_dir / "weight_check_2023_2024.csv", index=False)
    X.fig_variants(wct, cfg["k"], "Weight check inside 2023-2024: hits in the top k", fig_dir / "weight_check_variants.png")
    log(wct[wct.k == cfg["k"]][["method", "hits", "precision", "chance_hits", "spearman_vs_growth"]].round(2).to_string(index=False))

    if args.mode == "real" and not cfg["decisions_confirmed"]:
        log("\nSTOPPED before the 2025 validation, on purpose.\n"
            "Agree the decisions with the mentor (hit rule, saturated set, visitor segments; weights after reading the\n"
            "weight check above), write them in iteration3_config.json, set \"decisions_confirmed\": true, and run again.\n"
            f"Weight-check outputs are in {tab_dir} and {fig_dir}.")
        sys.exit(2)

    log("[3/6] 2025 validation against the baseline")
    lock = X.check_lock(out_dir / "decisions_lock.json", cfg)
    if lock.get("changed_after_first_run"):
        log("    WARNING: " + lock["warning"])
    main_run = X.run_validation(inp, cfg)
    res, obj = main_run["result"], main_run["result"]["objectives"]
    vt = res["table"]
    vt.to_csv(tab_dir / "validation_2025.csv", index=False)
    main_run["sensitivity"].to_csv(tab_dir / "validation_hit_rule_sensitivity.csv", index=False)
    ver = X.verdict(main_run, cfg["k"])
    log(f"    saturated set: {fmt_codes(main_run['saturated'], names)}")
    log(f"    index {ver['index_hits']} hits vs baseline {ver['baseline_hits']} (chance {ver['chance_hits']:.1f}) in the top {cfg['k']}"
        f" -> objective 5 {'MET' if obj['objective_5_met'] else 'NOT met'}")
    X.fig_precision(vt, "2025 validation: hits in the top k (index built on data up to Dec 2024)", fig_dir / "validation_precision.png")
    X.fig_variants(vt, cfg["k"], "2025 validation: index, reported variants and baseline", fig_dir / "validation_variants.png")
    X.fig_scatter(main_run, names, cfg["k"], fig_dir / "validation_scatter.png")

    if args.skip_sensitivity:
        sens = pd.DataFrame([{"scenario": "as configured", "group": "main", **ver}])
    else:
        log("    sensitivity runs (reported, not used to choose):")
        sens = X.sensitivity_runs(inp, cfg, main_run, log=lambda m: log("  " + m))
    sens.to_csv(tab_dir / "sensitivity.csv", index=False)
    X.fig_sensitivity(sens, cfg["k"], fig_dir / "sensitivity.png")
    log("    missing-days check (I17)")
    i17 = X.i17_check(inp, cfg, main_run)
    log(f"    {i17}")

    log("[4/6] risk ranking, risk levels, clusters, map")
    idx = main_run["index"]
    levels = RM.risk_levels(idx, cuts=tuple(cfg["risk_cuts"]))
    cl = X.build_clusters(idx)
    cl_ok = cl is not None and "error" not in cl
    rank = X.ranking_table(main_run, inp, cfg, levels, cl if cl_ok else None)
    rank.round(4).reset_index().to_csv(tab_dir / "risk_ranking.csv", index=False)
    X.fig_top_emerging(rank, fig_dir / "top_emerging.png")
    if cl_ok:
        cl["profiles"].to_csv(tab_dir / "cluster_profiles.csv")
        if cl["k_table"] is not None:
            cl["k_table"].to_csv(tab_dir / "cluster_k_choice.csv", index=False)
        X.fig_clusters(cl, fig_dir / "cluster_profiles.png")
    if inp.geometry_path:
        geo, schematic = RM.load_geometry(inp.geometry_path), False
    else:
        geo, schematic = RM.fake_geometry(names), True
    top5 = list(rank[rank.eligible & ~rank.already_saturated].nlargest(3, "eti").index)
    fig = RM.draw(geo, levels, "Emerging touristification risk by barri" + (" (SYNTHETIC DATA)" if args.mode == "synthetic" else ""),
                  subtitle="Index built on data up to Dec 2024 · already saturated barris shown in their own colour",
                  label=top5, schematic=schematic)
    fig.savefig(fig_dir / "risk_map.png", dpi=170, facecolor=RM.SURFACE)

    log("[5/6] profile sheets")
    ps = cfg["profile_sheets"]
    codes = X.select_profiles(rank, ps["which"], int(ps["max"]))
    facts = X.profile_sheets(codes, rank, main_run, inp, cfg, out_dir / "profile_sheets.pdf",
                             png_dir=out_dir / "profile_sheets_png", mode=args.mode)
    facts.to_csv(tab_dir / "profile_sheets_index.csv", index=False)
    log(f"    {len(codes)} sheets -> {out_dir / 'profile_sheets.pdf'}")

    log("[6/6] summary and results bundle")
    em = rank[rank.eligible & ~rank.already_saturated].nlargest(15, "eti")
    top_md = em[["name", "district", "eti", "risk_level", "drivers"]].round(2).reset_index().pipe(X.md_table)
    sens_md = sens[["scenario", "index_hits", "baseline_hits", "chance_hits", "index_beats_baseline"]].round(1).pipe(X.md_table)
    cl_md = cl["profiles"].reset_index().pipe(X.md_table) if cl_ok else ""
    summary = {
        "version": X.VERSION, "mode": args.mode, "decisions": X.decisions(cfg), "decisions_hash": X.decisions_hash(cfg),
        "confirmed": cfg["decisions_confirmed"], "decided_on": cfg["decided_on"], "decided_with": cfg["decided_with"],
        "lock": lock, "data_quality": dq, "saturated": main_run["saturated"],
        "weight_check": X.verdict(wc, cfg["k"]), "validation": ver, "objectives": obj,
        "hit_rule_sensitivity": main_run["sensitivity"].to_dict(orient="records"),
        "sensitivity": sens.to_dict(orient="records"), "i17": i17,
        "coverage": E.coverage(idx), "eligible_for_ranking": int(idx["eti_eligible"].sum()),
        "risk_level_counts": levels.value_counts().reindex(RM.ORDER).fillna(0).astype(int).to_dict(),
        "at_risk": [c for c in rank.index if rank.loc[c, "risk_level"] in O.AT_RISK],
        "clusters": cl["quality"] if cl_ok else {"error": (cl or {}).get("error")},
        "profiles": {"n": len(codes), "codes": codes}, "notes": inp.notes,
        "runtime_s": round(time.time() - t0, 1),
    }
    s_json = X.to_jsonable({k: v for k, v in summary.items()})
    (out_dir / "summary.json").write_text(json.dumps(s_json, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_md({**summary, "_names": names, "_top_md": top_md, "_sens_md": sens_md, "_cl_md": cl_md},
                     out_dir / "summary.md")
    bundle = X.zip_dir(out_dir, out_dir / f"Team101C.Iteration3Results.v{X.VERSION}.zip")
    log(f"\nDone in {time.time() - t0:.0f} s. Read {out_dir / 'summary.md'} first.")
    log(f"Results bundle (aggregated tables, figures, profile sheets; no trip or visitor counts): {bundle}")
    if args.mode == "real":
        log("It is derived from confidential Telefónica data: share it only as the team agreed (risk R10).")


if __name__ == "__main__":
    main()
