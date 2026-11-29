"""RADAR-BCN | Model v2 and coverage: does RADAR beat last year, and how much of the extra pressure does it cover?

    python -m forecast.run_v2                       # real data, locally only (risk R10)
    python -m forecast.run_v2 --mode synthetic      # FAKE data, checks the code end to end
    python -m forecast.run_v2 --seal --exclude-unverified   # real: also seal the v2 forecasts (after committing)

Rules: config/forecast_v2_config.json (fixed before any real run) on top of config/forecast_config.json. Method: forecast/v2.py.
Writes outputs/<mode>/forecast_v2/V2_SHEET.md (read first), v2.json, tables/ and live/live_forecasts_v2.csv:
shares, percentages, ranks and correlations only, no visitor counts. The v1 outputs and seal are never touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shared import codes as C
from forecast import v1 as F
from forecast import v2 as F2
from shared import common as X
from shared import periods as PR
from shared import barris as sp
from shared import tourism as TM
from forecast.run_v1 import git_head, sha
from shared.common import committed_unchanged

ROOT = Path(__file__).resolve().parents[1]
pct = lambda v: (np.exp(v) - 1) * 100


def log(m=""):
    print(m, flush=True)


def build(td_b, td_c, pop, cal, cfg, v2, dist):
    tb, tc = PR.filter_visitors(td_b, cfg["visitors_primary"]), PR.filter_visitors(td_c, cfg["visitors_primary"])
    b, c = PR.daily_panel(tb, tc, pop)
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    p = F.make_panel(b, c, cat, pop)
    wins = PR.windows(cal)
    tg = F2.targets_v2(wins, p.days[0], p.days[-1])
    ex = pd.concat([F2.examples_v2(p, tg, L, cfg["anchor_days"], cfg["min_window_coverage"], False, dist, v2["near_event_km"])
                    for L in cfg["leads_days"]], ignore_index=True)
    bt = F2.backtest_v2(ex, cfg["eval_years"], cfg["ridge_alpha"], tuple(cfg["eval_kinds"]))
    eligible = [x for x in p.barris if p.pop.get(x, 0) >= PR.MIN_POP]
    sc = F.score(bt, eligible, cfg["top_k"], F2.MODELS_V2)
    return p, wins, ex, bt, eligible, sc


def live_v2(p, wins, cfg, v2, dist, rated, eligible, names, qf, out: Path, args) -> dict:
    lc = json.loads((ROOT / "config" / "live_config.json").read_text(encoding="utf-8"))
    future = F2.add_second_edition(F.live_targets(wins, p.days[-1], lc["horizon_end"]), wins)
    unverified = future.loc[future.get("check", pd.Series("", index=future.index)) == "verify", "target"].tolist()
    if args.exclude_unverified:
        future = future[~future["target"].isin(unverified)]
    if future.empty:
        return {}
    past = F2.targets_v2(wins, p.days[0], p.days[-1])
    lf = F2.live_forecast_v2(p, past, future, cfg["anchor_days"], cfg["min_window_coverage"], cfg["ridge_alpha"], dist,
                             v2["near_event_km"])
    lf["name"] = lf["barri"].map(names)
    lf["eligible"] = lf["barri"].isin(set(eligible))
    lf["forecast_pct"] = pct(lf["radar"]).round(lc["decimals"])
    lf["seasonal_naive_pct"] = pct(lf["b2"]).round(lc["decimals"])
    lf["quality_flag"] = lf["barri"].isin(set(qf["barri"]))
    lf["rank"] = lf[lf["barri"].isin(rated)].groupby("target")["forecast_pct"].rank(ascending=False, method="first")
    lf = lf.sort_values(["start", "target", "barri"])
    cols = ["target", "key", "kind", "start", "end", "lead", "barri", "name", "eligible", "host", "has_last_year",
            "quality_flag", "model_used", "forecast_pct", "seasonal_naive_pct", "rank"]
    (out / "live").mkdir(parents=True, exist_ok=True)
    f = out / "live" / "live_forecasts_v2.csv"
    lf[cols].to_csv(f, index=False, float_format=f"%.{lc['decimals']}f", lineterminator="\n", encoding="utf-8")
    # extra columns for the dashboard (not part of the sealed file)
    lf.assign(vs_average_pct=((np.exp(lf["anchor_log"] + lf["radar"] - lf["year_log"]) - 1) * 100).round(1))[
        ["target", "barri", "vs_average_pct"]].to_csv(out / "live" / "live_v2_vs_average.csv", index=False)
    return {"_lf": lf, "file": str(f), "sha256": sha(f), "n_windows": int(lf["target"].nunique()), "unverified": unverified,
            "data_end": f"{p.days[-1]:%Y-%m-%d}", "quality_flagged": sorted(qf["barri"]),
            "windows": lf.drop_duplicates("target")[["target", "start", "end", "lead"]].astype(str).to_dict(orient="records")}


def accuracy_by_lead(p, wins, cfg, v2, dist, eligible) -> pd.DataFrame:
    """Expected accuracy of the sealed v2 forecasts at long leads: same anchor rule as the sealed forecasts
    (latest ordinary days), every 2024-2025 window (exploratory, as in v1)."""
    lc = json.loads((ROOT / "config" / "live_config.json").read_text(encoding="utf-8"))
    past = F2.targets_v2(wins, p.days[0], p.days[-1])
    leads = sorted(set(cfg["leads_days"]) | set(lc["check_leads_days"]))
    exL = pd.concat([F2.examples_v2(p, past, L, cfg["anchor_days"], cfg["min_window_coverage"], True, dist, v2["near_event_km"])
                     for L in leads], ignore_index=True)
    scL = F.score(F2.backtest_v2(exL, cfg["eval_years"], cfg["ridge_alpha"], tuple(cfg["eval_kinds"])), eligible, cfg["top_k"],
                  (F2.V2, "B2 own last year"))
    return F.summary(scL).pivot_table(index="lead", columns="model", values="spearman")


def product_outputs(p, bt, sc, summ, live, qf, acc, eligible, names, cfg, out: Path, syn: bool, model: str = F2.V2) -> dict:
    """The dashboard runs on the chosen model: the same files as forecast/run_v1.py writes, with RADAR = `model`
    (v2 here, v3 from forecast/run_v3.py), in <out>/product/ (alert levels by forecast/actions.py, unchanged rules).
    The v1 outputs are not touched. live["product_csv"], if given, is the live file in the v1 layout."""
    from forecast import run_v1 as RF
    prod = out / "product"
    (prod / "tables").mkdir(parents=True, exist_ok=True)
    (prod / "live").mkdir(parents=True, exist_ok=True)
    others = [c for c in ("RADAR", "RADAR v2", "RADAR v3") if c != model]
    as_v1 = lambda d: d.drop(columns=[c for c in others if c in d]).rename(columns={model: F2.V1})
    btp = as_v1(bt)
    scp = sc[~sc["model"].isin(others)].replace({"model": {model: F2.V1}})
    smp = summ[~summ["model"].isin(others)].replace({"model": {model: F2.V1}})
    scp.round(4).to_csv(prod / "tables" / "scores_by_window.csv", index=False)
    smp.round(4).to_csv(prod / "tables" / "summary_by_lead.csv", index=False)
    pt = btp.assign(name=btp["barri"].map(names), actual_pct=pct(btp["y"]), **{f"{m}_pct": pct(btp[m]) for m in F.MODELS})
    pt[["target", "kind", "year", "lead", "barri", "name", "host", "actual_pct"] + [f"{m}_pct" for m in F.MODELS]] \
        .round(2).to_csv(prod / "tables" / "predictions_uplift_pct.csv", index=False)
    lc = json.loads((ROOT / "config" / "live_config.json").read_text(encoding="utf-8"))
    near = lambda L: acc.index[np.argmin(np.abs(acc.index.to_numpy() - L))]
    conf = {}
    lf = live.get("_lf")
    if lf is not None and len(lf):
        for t, g in lf.groupby("target", sort=False):
            r = float(acc.loc[near(int(g["lead"].iloc[0])), model])
            conf[t] = "high" if r >= lc["confidence"]["high"] else "medium" if r >= lc["confidence"]["medium"] else "low"
        if live.get("product_csv") is not None:
            live["product_csv"].to_csv(prod / "live" / "live_forecasts.csv", index=False, float_format="%.2f", lineterminator="\n")
        else:
            (prod / "live" / "live_forecasts.csv").write_bytes(Path(live["file"]).read_bytes())
    lv = {"_lf": lf, "_qf": qf, "confidence": conf}
    alerts = RF.alerts_block({"panel": p, "backtest": btp, "eligible": eligible}, lv, names, prod, cfg)
    lead = cfg["primary_lead_days"]
    pr = F.paired(scp, F2.V1, "B2 own last year", lead)
    s_l = smp[smp["lead"] == lead].set_index("model")
    rr, rb = float(s_l.loc[F2.V1, "spearman"]), float(s_l.loc["B2 own last year", "spearman"])
    fj = {"mode": "synthetic" if syn else "real", "model": model if model != F2.V1 else "RADAR v1", "success": bool(pr.get("n") and rr > 0 and rr > rb and pr["ci90"][0] > 0),
          "radar_spearman": rr, "b2_spearman": rb, "paired_vs_b2": pr,
          "live": {"sha256": live.get("sha256"), "data_end": live.get("data_end"), "confidence": conf,
                   "quality_flagged": live.get("quality_flagged", sorted(qf["barri"])),
                   "accuracy_by_lead": {int(k): round(float(v), 3) for k, v in acc[model].items()},
                   "accuracy_by_lead_last_year": {int(k): round(float(v), 3) for k, v in acc["B2 own last year"].items()}},
          "alerts": {k: v for k, v in alerts.items() if k != "sheet"}}
    (prod / "forecast.json").write_text(json.dumps(X.to_jsonable(fj), indent=2), encoding="utf-8")
    return {"sheet": alerts["sheet"], "confidence": conf}


def seal_v2(live: dict, cfg_hash: str, args):
    if args.mode != "real":
        log("Not sealed: only real-data forecasts are sealed."); return
    if not live.get("sha256"):
        log("Not sealed: no live forecasts."); return
    if live["unverified"] and not args.exclude_unverified:
        log("Not sealed: some windows still have dates to verify (calendar column check), or use --exclude-unverified."); return
    head, dirty = git_head()
    if dirty or not head:
        log("Not sealed: commit your changes first, so the seal points at the exact code that made the forecasts."); return
    cal_sha = sha(ROOT / "data" / "public" / "calendar_bcn_2023_2025.csv")[:12]
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    block = [f"## Sealed {stamp} · model v2", "",
             f"- sha256 of `outputs/real/forecast_v2/live/live_forecasts_v2.csv`: `{live['sha256']}`",
             f"- code commit `{head}` · forecast_v2_config sha256 `{cfg_hash[:12]}` · calendar sha256 `{cal_sha}` · data up to {live['data_end']}",
             f"- made with `python -m forecast.run_v2{' --exclude-unverified' if args.exclude_unverified else ''}`; the model-v1 seal above is unchanged",
             f"- {live['n_windows']} windows: " + ", ".join(f"{w['target']} ({w['start']} to {w['end']}, {w['lead']} days ahead)"
                                                         for w in live["windows"]),
             f"- data-quality flags (left out of rankings): {', '.join(live['quality_flagged']) or 'none'}"]
    if args.seal_note:
        block += [f"- note: {args.seal_note}"]
    path = ROOT / "SEALED_FORECASTS.md"
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(txt.rstrip("\n") + "\n\n" + "\n".join(block + [""]), encoding="utf-8")
    log(f"Sealed. Fingerprint added to {path.name}: commit and push it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--seal-note", default="")
    ap.add_argument("--exclude-unverified", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    v2, cfg, raw = F2.load_config(ROOT)
    cfg_hash, clean = hashlib.sha256(raw).hexdigest(), committed_unchanged(ROOT / "config" / "forecast_v2_config.json")
    pcfg = PR.load_config(ROOT / "config" / "periods_config.json")
    paths = dict(pcfg["paths"])
    syn = args.mode == "synthetic"
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(pcfg["calendar"])
    out = ROOT / "outputs" / args.mode / "forecast_v2"
    if syn:
        from synthetic.daily_data import write_synthetic_daily
        paths.update(write_synthetic_daily(ROOT / "outputs" / "synthetic" / "forecast" / "_inputs", pop, cal))
    miss = [f"{k}: {paths[k]}" for k in ("tourism_zip", "codemap") if not Path(paths[k]).exists()]
    if miss:
        log("Missing input files:\n  " + "\n  ".join(miss)); sys.exit(1)
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    log(f"RADAR model v2 and coverage · mode={args.mode} · config {cfg_hash[:12]}")
    cmap = C.load_codemap(paths["codemap"])
    td_b, td_c = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    dist = F2.centroid_km(ROOT / v2["geometry"])
    p, wins, ex, bt, eligible, sc = build(td_b, td_c, pop, cal, cfg, v2, dist)
    lead = cfg["primary_lead_days"]
    log(f"    {sc['target'].nunique()} windows backtested in {time.time() - t0:.0f} s")
    lc = json.loads((ROOT / "config" / "live_config.json").read_text(encoding="utf-8"))
    qf = F.quality_flags(p, lc["quality_max_ratio"])
    rated = [b for b in eligible if b not in set(qf["barri"])]

    # verdict (same rule as v1)
    summ = F.summary(sc)
    s_l = summ[summ["lead"] == lead].set_index("model")
    rho = {m: float(s_l.loc[m, "spearman"]) for m in s_l.index}
    pr_b2 = F.paired(sc, F2.V2, "B2 own last year", lead)
    pr_v1 = F.paired(sc, F2.V2, F2.V1, lead)
    pr_v1b2 = F.paired(sc, F2.V1, "B2 own last year", lead)
    success = bool(pr_b2.get("n", 0) and rho[F2.V2] > 0 and rho[F2.V2] > rho["B2 own last year"] and pr_b2["ci90"][0] > 0)
    by_lead = []
    for ld in cfg["leads_days"]:
        for a, b in ((F2.V2, "B2 own last year"), (F2.V2, F2.V1), (F2.V1, "B2 own last year")):
            q = F.paired(sc, a, b, ld)
            if q.get("n"):
                by_lead.append({"lead": ld, "comparison": f"{a} - {b}", "windows": q["n"], "mean diff": round(q["mean_diff"], 3),
                                "90% interval": f"[{q['ci90'][0]:+.3f}, {q['ci90'][1]:+.3f}]", "wins": q["wins"], "losses": q["losses"]})

    # coverage
    cv = v2["coverage"]
    k0 = cv["budget_k"][0]
    cov = F2.coverage(bt, p.pop, rated, k0, cv["lead"], v2["hotspot_vs_average_pct"])
    strategies = ["RADAR v2", "RADAR v1", "Last year", "Static map", "Random", "Best possible"]
    curve = []
    for k in cv["curve_k"]:
        ck = F2.coverage(bt, p.pop, rated, k, cv["lead"], v2["hotspot_vs_average_pct"])
        if len(ck):
            curve.append({"k": k, **{s: float(ck[s].mean()) for s in strategies},
                          **{f"{s} · hotspots": float(ck[f"{s} · hotspots"].mean()) for s in strategies}})
    curve = pd.DataFrame(curve)
    cmp = {f"RADAR v2 - {b}": F2.paired_cols(cov, "RADAR v2", b) for b in ("Static map", "Last year", "RADAR v1")}
    cmp["RADAR v1 - Static map"] = F2.paired_cols(cov, "RADAR v1", "Static map")
    cmp_hot = {f"RADAR v2 - {b}": F2.paired_cols(cov, "RADAR v2 · hotspots", f"{b} · hotspots") for b in ("Static map", "Last year", "RADAR v1")}
    mean_cov = {s: float(cov[s].mean()) for s in strategies} if len(cov) else {}
    mean_hot = {s: float(cov[f"{s} · hotspots"].mean()) for s in strategies} if len(cov) else {}
    primary_ok = bool(cmp["RADAR v2 - Static map"].get("n") and cmp["RADAR v2 - Static map"]["ci90"][0] > 0)

    # live v2, and the product files the dashboard reads (RADAR = v2)
    live = live_v2(p, wins, cfg, v2, dist, set(rated), eligible, names, qf, out, args)
    acc = accuracy_by_lead(p, wins, cfg, v2, dist, eligible)
    prod = product_outputs(p, bt, sc, summ, live, qf, acc, eligible, names, cfg, out, syn)

    # tables
    sc.round(4).to_csv(tab / "scores_by_window_v2.csv", index=False)
    summ.round(4).to_csv(tab / "summary_by_lead_v2.csv", index=False)
    cov.round(4).to_csv(tab / "coverage_by_window.csv", index=False)
    curve.round(4).to_csv(tab / "coverage_curve.csv", index=False)
    exl = ex[ex["lead"] == lead]
    coefs = F2.RadarV2(cfg["ridge_alpha"]).fit(exl.dropna(subset=["y", "y_city"])).coefficients()
    coefs.round(4).rename("standardised_coefficient").to_csv(tab / "radar_v2_coefficients.csv")

    # sheet
    P = lambda x: f"{x * 100:.0f}%"
    L = [f"# RADAR model v2 and coverage ({args.mode} data)", ""]
    if syn:
        L += ["> **SYNTHETIC DATA. Nothing below is a finding.**", ""]
    L += [f"Rules: `config/forecast_v2_config.json` fixed on {v2['fixed_on']} (sha256 {cfg_hash[:12]}"
          + ("" if clean is None else ", unchanged since the last commit" if clean else ", **not committed or MODIFIED**")
          + "), on top of `config/forecast_config.json`. Visitors = " + cfg["visitors_primary"] + ".", "",
          f"## 1 · If the city can reinforce {k0} barris before each peak, how much of the extra pressure does it cover?", "",
          f"{len(cov)} windows of 2024-2025, choice made {cv['lead']} days ahead, {len(rated)} rated barris. Share of all the "
          "extra visitors (above each barri's average day) that land in the chosen barris; hotspots = barris at least "
          f"+{v2['hotspot_vs_average_pct']}% above their average day.", ""]
    if len(cov):
        L += [X.md_table(pd.DataFrame([{"strategy": s, "extra pressure covered": P(mean_cov[s]),
                                        "hotspots found": P(mean_hot[s]) if np.isfinite(mean_hot[s]) else "–"} for s in strategies])), ""]
        c0 = cmp["RADAR v2 - Static map"]
        L += [f"**Primary: RADAR v2 vs the static map: {'BETTER' if primary_ok else 'NOT SHOWN'}.** Difference "
              f"{c0['mean_diff'] * 100:+.1f} points, 90% interval [{c0['ci90'][0] * 100:+.1f}, {c0['ci90'][1] * 100:+.1f}], "
              f"better in {c0['wins']} windows, worse in {c0['losses']}. RADAR v2 reaches {P(mean_cov['RADAR v2'] / mean_cov['Best possible'])} "
              "of the best possible choice.", "",
              X.md_table(pd.DataFrame([{"comparison": a, "windows": q["n"], "mean diff (points)": round(q["mean_diff"] * 100, 1),
                                        "90% interval": f"[{q['ci90'][0] * 100:+.1f}, {q['ci90'][1] * 100:+.1f}]",
                                        "wins": q["wins"], "losses": q["losses"]} for a, q in cmp.items() if q.get("n")])), "",
              "Hotspots found, RADAR v2 minus each strategy (points, 90% interval over windows; reported, not the primary):", "",
              X.md_table(pd.DataFrame([{"comparison": a, "windows": q["n"], "mean diff (points)": round(q["mean_diff"] * 100, 1),
                                        "90% interval": f"[{q['ci90'][0] * 100:+.1f}, {q['ci90'][1] * 100:+.1f}]",
                                        "wins": q["wins"], "losses": q["losses"]} for a, q in cmp_hot.items() if q.get("n")])), "",
              "Coverage by budget (mean over windows):", "",
              X.md_table(curve[["k"] + strategies].assign(**{s: curve[s].map(P) for s in strategies})), ""]
    L += [f"## 2 · Model v2 vs last year ({lead} days ahead): **{'SUCCESS' if success else 'NOT MET'}**", "",
          f"- Mean Spearman: RADAR v2 {rho[F2.V2]:+.3f}, RADAR v1 {rho[F2.V1]:+.3f}, last year (B2) {rho['B2 own last year']:+.3f}, over {pr_b2.get('n', 0)} windows.",
          f"- v2 minus last year: {pr_b2.get('mean_diff', np.nan):+.3f}, 90% interval [{pr_b2['ci90'][0]:+.3f}, {pr_b2['ci90'][1]:+.3f}].",
          f"- v2 minus v1: {pr_v1.get('mean_diff', np.nan):+.3f}, 90% interval [{pr_v1['ci90'][0]:+.3f}, {pr_v1['ci90'][1]:+.3f}] (reported, not the rule).", "",
          X.md_table(pd.DataFrame(by_lead)), "",
          "All models:", "",
          X.md_table(summ.assign(error_pct=pct(summ["mae"])).round(3)[["lead", "model", "windows", "spearman", "error_pct", "top_k_precision", "chance"]]), "",
          f"Each window, {lead} days ahead:", "",
          X.md_table(sc[sc["lead"] == lead].pivot_table(index=["kind", "target"], columns="model", values="spearman").round(3)
                     .reset_index()[["kind", "target", "B2 own last year", F2.V1, F2.V2]]), "",
          "## What drives a peak in v2 (standardised coefficients, all finished windows)", "",
          X.md_table(coefs.round(3).rename("coefficient").rename_axis("feature").reset_index()), ""]
    L += ["## Alert levels with model v2 (the dashboard runs on these)", ""] + prod["sheet"][2:]
    if live:
        L += ["## Sealed forecasts with v2", "",
              f"`live/live_forecasts_v2.csv`, sha256 `{live['sha256']}`, {live['n_windows']} windows from data up to {live['data_end']}. "
              "`--seal` records it in SEALED_FORECASTS.md as a separate model-v2 seal; the v1 seal is unchanged.", ""]
    L += ["Shares, percentages, correlations and ranks only; no visitor counts. Derived from confidential data: share only "
          "as agreed (risk R10).", ""]
    (out / "V2_SHEET.md").write_text("\n".join(L), encoding="utf-8")
    (out / "v2.json").write_text(json.dumps(X.to_jsonable({
        "mode": args.mode, "config_sha256": cfg_hash, "config_unchanged": clean, "lead": lead,
        "spearman": rho, "success_v2": success, "paired_v2_b2": pr_b2, "paired_v2_v1": pr_v1, "paired_v1_b2": pr_v1b2,
        "coverage": {"k": k0, "lead": cv["lead"], "windows": int(len(cov)), "rated": len(rated), "mean": mean_cov,
                     "hotspots": mean_hot, "compare": cmp, "compare_hotspots": cmp_hot, "primary_better": primary_ok,
                     "curve": curve.to_dict(orient="records"),
                     "by_window": cov[["target", "kind", "year"] + strategies].round(4).to_dict(orient="records") if len(cov) else []},
        "live": {k: v for k, v in live.items() if not k.startswith("_")}, "confidence": prod["confidence"],
        "accuracy_by_lead": {int(k): round(float(v), 3) for k, v in acc[F2.V2].items()}, "runtime_s": round(time.time() - t0, 1)}), indent=2), encoding="utf-8")
    log(f"Coverage at {k0} barris: RADAR v2 {P(mean_cov.get('RADAR v2', np.nan))} · static map {P(mean_cov.get('Static map', np.nan))} "
        f"· last year {P(mean_cov.get('Last year', np.nan))} · best possible {P(mean_cov.get('Best possible', np.nan))}" if mean_cov else "No coverage windows.")
    log(f"Model v2 vs last year at {lead} days: {'SUCCESS' if success else 'NOT MET'} "
        f"({pr_b2.get('mean_diff', np.nan):+.3f} [{pr_b2['ci90'][0]:+.3f}, {pr_b2['ci90'][1]:+.3f}])")
    if live.get("sha256"):
        log(f"Live v2 forecasts: {live['file']}\n    sha256 {live['sha256']}")
    if args.seal:
        seal_v2(live, cfg_hash, args)
    log(f"Done in {time.time() - t0:.0f} s. Read {out / 'V2_SHEET.md'}")
    if not syn:
        log("Derived from confidential Telefonica data: share it only as agreed (risk R10).")


if __name__ == "__main__":
    main()
