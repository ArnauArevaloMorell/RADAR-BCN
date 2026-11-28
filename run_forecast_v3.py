"""RADAR-BCN | Model v3: a weekly, probabilistic crowd forecast. Also: who carries the load (uses.py).

    python run_forecast_v3.py                       # real data, locally only (risk R10)
    python run_forecast_v3.py --mode synthetic      # FAKE data, checks the code end to end
    python run_forecast_v3.py --seal                # real: also seal the v3 forecasts (after committing)

Rules: forecast_v3_config.json (fixed before any real run) on top of forecast_v2_config.json and forecast_config.json.
Writes outputs/<mode>/forecast_v3/V3_SHEET.md (read first), v3.json, tables/ and live/live_forecasts_v3.csv:
probabilities, percentages, shares, day counts and ranks only. The v1 and v2 outputs and seals are never touched.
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

import codes as C
import forecast as F
import forecast_v2 as F2
import forecast_v3 as F3
import iteration3 as X
import periods as PR
import spillover as sp
import tourism as TM
import uses as U
from run_forecast import committed_unchanged, git_head, sha

ROOT = Path(__file__).resolve().parent
pct = lambda v: (np.exp(v) - 1) * 100


def log(m=""):
    print(m, flush=True)


def panel(td_b, td_c, pop, cal, vis):
    b, c = PR.daily_panel(PR.filter_visitors(td_b, vis), PR.filter_visitors(td_c, vis), pop)
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    return F.make_panel(b, c, cat, pop)


def seal_v3(live: dict, cfg_hash: str, args):
    if args.mode != "real":
        log("Not sealed: only real-data forecasts are sealed."); return
    head, dirty = git_head()
    if dirty or not head:
        log("Not sealed: commit your changes first, so the seal points at the exact code that made the forecasts."); return
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    block = [f"## Sealed {stamp} · model v3 (weekly, with probabilities)", "",
             f"- sha256 of `outputs/real/forecast_v3/live/live_forecasts_v3.csv`: `{live['sha256']}`",
             f"- code commit `{head}` · forecast_v3_config sha256 `{cfg_hash[:12]}` · data up to {live['data_end']}",
             f"- {live['n_weeks']} weeks from {live['first_week']} and {live['n_windows']} critical windows; the v1 and v2 seals above are unchanged"]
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
    args = ap.parse_args()
    t0 = time.time()
    raw = (ROOT / "forecast_v3_config.json").read_bytes()
    v3, cfg_hash, clean = json.loads(raw), hashlib.sha256(raw).hexdigest(), committed_unchanged(ROOT / "forecast_v3_config.json")
    v2, cfg, _ = F2.load_config(ROOT)
    pcfg = PR.load_config(ROOT / "periods_config.json")
    paths = dict(pcfg["paths"])
    syn = args.mode == "synthetic"
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(pcfg["calendar"])
    out = ROOT / "outputs" / args.mode / "forecast_v3"
    if syn:
        from make_synthetic_daily import write_synthetic_daily
        paths.update(write_synthetic_daily(ROOT / "outputs" / "synthetic" / "forecast" / "_inputs", pop, cal))
    miss = [f"{k}: {paths[k]}" for k in ("tourism_zip", "codemap") if not Path(paths[k]).exists()]
    if miss:
        log("Missing input files:\n  " + "\n  ".join(miss)); sys.exit(1)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "live").mkdir(parents=True, exist_ok=True)
    log(f"RADAR model v3 (weekly, probabilistic) · mode={args.mode} · config {cfg_hash[:12]}")
    cmap = C.load_codemap(paths["codemap"])
    td_b, td_c = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    p = panel(td_b, td_c, pop, cal, cfg["visitors_primary"])
    p_i = panel(td_b, td_c, pop, cal, "international")
    dist = F2.centroid_km(ROOT / v2["geometry"])
    W = F3.neighbour_weights(dist, v3["neighbour_km"])
    wins = PR.windows(cal)
    tg = F2.targets_v2(wins, p.days[0], p.days[-1])
    a, mc, nk = cfg["anchor_days"], cfg["min_window_coverage"], v2["near_event_km"]
    ex = pd.concat([F2.examples_v2(p, tg, L, a, mc, False, dist, nk) for L in cfg["leads_days"]], ignore_index=True)
    exi = pd.concat([F2.examples_v2(p_i, tg, L, a, mc, False, dist, nk) for L in cfg["leads_days"]], ignore_index=True)
    ex = F3.add_v3_features(ex, exi, W)
    log(f"    examples built in {time.time() - t0:.0f} s")
    eligible = [x for x in p.barris if p.pop.get(x, 0) >= PR.MIN_POP]
    lc = json.loads((ROOT / "live_config.json").read_text(encoding="utf-8"))
    qf = F.quality_flags(p, lc["quality_max_ratio"])
    rated = [b for b in eligible if b not in set(qf["barri"])]
    hp, folds, lead = v3["hotspot_pct"], v3["oof_folds"], cfg["primary_lead_days"]
    bw = F3.backtest_v3(ex, cfg["eval_years"], cfg["ridge_alpha"], ("week",), hp, folds)
    bc = F3.backtest_v3(ex, cfg["eval_years"], cfg["ridge_alpha"], tuple(cfg["eval_kinds"]), hp, folds)
    log(f"    {bw['target'].nunique()} weeks and {bc['target'].nunique()} critical windows backtested in {time.time() - t0:.0f} s")
    sw = F.score(bw, rated, cfg["top_k"], F3.MODELS_V3)
    scr = F.score(bc, rated, cfg["top_k"], F3.MODELS_V3)
    summ_w, summ_c = F.summary(sw), F.summary(scr)

    # verdict
    rank = F.paired(sw, F3.V3, "B2 own last year", lead)
    br = F3.brier(bw, rated, lead)
    ok_rank = bool(rank.get("n") and rank["ci90"][0] > 0)
    ok_prob = bool(br.get("n") and br["ci90"][0] > 0)
    success = ok_rank and ok_prob
    rows = []
    for ld in cfg["leads_days"]:
        for nm_, scx in (("weeks", sw), ("critical windows (seen before)", scr)):
            for x, y in ((F3.V3, "B2 own last year"), (F3.V3, F2.V2)):
                q = F.paired(scx, x, y, ld)
                if q.get("n"):
                    rows.append({"set": nm_, "lead": ld, "comparison": f"{x} - {y}", "windows": q["n"],
                                 "mean diff": round(q["mean_diff"], 3), "90% interval": f"[{q['ci90'][0]:+.3f}, {q['ci90'][1]:+.3f}]",
                                 "wins": q["wins"], "losses": q["losses"]})
    br_by = {ld: F3.brier(bw, rated, ld) for ld in cfg["leads_days"]}
    br_c = F3.brier(bc, rated, lead)
    rel = F3.reliability(bw, rated, lead)

    # coverage on the critical windows (same measure as v2), and the expected accuracy at long leads (for confidence)
    v2c = v2["coverage"]
    cov = F2.coverage(bc, p.pop, rated, v2c["budget_k"][0], v2c["lead"], v2["hotspot_vs_average_pct"], models=(F3.V3, F2.V2, "B2 own last year"))
    strat = ["RADAR v3", "RADAR v2", "Last year", "Static map", "Random", "Best possible"]
    coverage = {}
    if len(cov):
        coverage = {"k": v2c["budget_k"][0], "lead": v2c["lead"], "windows": int(len(cov)), "rated": len(rated),
                    "mean": {k: float(cov[k].mean()) for k in strat}, "hotspots": {k: float(cov[f"{k} · hotspots"].mean()) for k in strat},
                    "compare": {f"RADAR v3 - {b}": F2.paired_cols(cov, "RADAR v3", b) for b in ("Static map", "Last year", "RADAR v2")}}
    lcl = sorted(set(cfg["leads_days"]) | set(lc["check_leads_days"]))
    exL = pd.concat([F2.examples_v2(p, tg, L, a, mc, True, dist, nk) for L in lcl], ignore_index=True)
    exLi = pd.concat([F2.examples_v2(p_i, tg, L, a, mc, True, dist, nk) for L in lcl], ignore_index=True)
    btL = F3.backtest_v3(F3.add_v3_features(exL, exLi, W), cfg["eval_years"], cfg["ridge_alpha"], tuple(cfg["eval_kinds"]), hp, 0)
    acc = F.summary(F.score(btL, eligible, cfg["top_k"], (F3.V3, "B2 own last year"))).pivot_table(index="lead", columns="model", values="spearman")
    s_c = summ_c[summ_c["lead"] == lead].set_index("model")["spearman"]
    better = bool(success and s_c.get(F3.V3, -9) >= s_c.get(F2.V2, 9))
    log(f"    v3 on the critical windows: Spearman {s_c.get(F3.V3, np.nan):+.3f} vs v2 {s_c.get(F2.V2, np.nan):+.3f}; "
        f"dashboard model: {'v3' if better else 'v2 (v3 not better)'}")

    # who carries the load (2024, the last full year)
    cd = U.crowded_days(p, 2024, hp, rated)
    fs = U.fund_shares(cd)

    # live: next weeks + sealed critical windows, with probabilities
    future_w = F3.future_weeks(p.days[-1], v3["live_weeks"])
    future_c = F2.add_second_edition(F.live_targets(wins, p.days[-1], lc["horizon_end"]), wins)
    if "check" in future_c:
        future_c = future_c[future_c["check"] != "verify"]
    future = pd.concat([future_w, future_c.drop(columns=[c for c in ("check", "name", "source") if c in future_c])], ignore_index=True)
    past = F2.targets_v2(wins, p.days[0], p.days[-1])
    lf = F3.live_v3(p, p_i, past, future, cfg, v2, v3, dist, W)
    live = {}
    if len(lf):
        lf["name"] = lf["barri"].map(names)
        lf["eligible"] = lf["barri"].isin(set(eligible))
        lf["quality_flag"] = lf["barri"].isin(set(qf["barri"]))
        lf["forecast_pct"] = pct(lf["radar"]).round(2)
        lf["vs_average_pct"] = ((np.exp(lf["anchor_log"] + lf["radar"] - lf["year_log"]) - 1) * 100).round(2)
        lf["p_hotspot"] = lf["p_hotspot"].round(3)
        lf["rank"] = lf[lf["barri"].isin(set(rated))].groupby("target")["vs_average_pct"].rank(ascending=False, method="first")
        lf = lf.sort_values(["start", "target", "barri"])
        cols = ["target", "key", "kind", "start", "end", "lead", "barri", "name", "eligible", "quality_flag",
                "forecast_pct", "vs_average_pct", "p_hotspot", "rank"]
        f = out / "live" / "live_forecasts_v3.csv"
        lf[cols].to_csv(f, index=False, float_format="%.3f", lineterminator="\n", encoding="utf-8")
        live = {"file": str(f), "sha256": sha(f), "data_end": f"{p.days[-1]:%Y-%m-%d}",
                "n_weeks": int((lf["kind"] == "week").groupby(lf["target"]).first().sum()),
                "n_windows": int(lf.loc[lf["kind"] != "week", "target"].nunique()),
                "first_week": str(future_w["start"].iloc[0].date())}

    # the dashboard's product files with RADAR = v3 (used by build_dashboard.py only if v3 is better, see v3.json)
    if len(lf):
        from run_forecast_v2 import product_outputs
        crit = lf[lf["kind"] != "week"].copy()
        crit["seasonal_naive_pct"] = pct(crit["b2"]).round(2)
        crit["model_used"] = "RADAR v3"
        crit["rank"] = crit[crit["barri"].isin(set(rated))].groupby("target")["forecast_pct"].rank(ascending=False, method="first")
        pcsv = crit[["target", "key", "kind", "start", "end", "lead", "barri", "name", "eligible", "host", "has_last_year",
                     "quality_flag", "model_used", "forecast_pct", "seasonal_naive_pct", "rank"]]
        product_outputs(p, bc, scr, summ_c, {"_lf": crit, "sha256": live.get("sha256"), "data_end": live.get("data_end"),
                                             "quality_flagged": sorted(qf["barri"]), "product_csv": pcsv},
                        qf, acc, eligible, names, cfg, out, syn, model=F3.V3)

    # tables
    sw.round(4).to_csv(out / "tables" / "scores_weeks.csv", index=False)
    scr.round(4).to_csv(out / "tables" / "scores_critical.csv", index=False)
    rel.round(4).to_csv(out / "tables" / "reliability.csv", index=False)
    fs.assign(name=fs["barri"].map(names)).to_csv(out / "tables" / "who_carries_the_load_2024.csv", index=False)
    exl = ex[ex["lead"] == lead].dropna(subset=["y", "y_city"])
    coefs = F3.RadarV3(cfg["ridge_alpha"], 0).fit(exl, spread=False).coefficients()
    coefs.round(4).rename("standardised_coefficient").to_csv(out / "tables" / "radar_v3_coefficients.csv")

    # sheet
    P = lambda x: f"{x * 100:.0f}%"
    L = [f"# RADAR model v3: a weekly, probabilistic crowd forecast ({args.mode} data)", ""]
    if syn:
        L += ["> **SYNTHETIC DATA. Nothing below is a finding.**", ""]
    L += [f"Rules: `forecast_v3_config.json` fixed on {v3['fixed_on']} (sha256 {cfg_hash[:12]}"
          + ("" if clean is None else ", unchanged since the last commit" if clean else ", **not committed or MODIFIED**")
          + f"). {len(rated)} rated barris. Hotspot = at least +{hp}% above the barri's average day.", "",
          f"## Verdict ({lead} days ahead, every week of 2024-2025): **{'SUCCESS' if success else 'NOT MET'}**", "",
          f"- (a) Ranking, v3 minus last year (B2) over {rank.get('n', 0)} weeks: {rank.get('mean_diff', np.nan):+.3f}, 90% interval "
          f"[{rank['ci90'][0]:+.3f}, {rank['ci90'][1]:+.3f}] → {'met' if ok_rank else 'not met'}." if rank.get("n") else "- (a) no weeks",
          f"- (b) Probabilities, Brier skill vs climatology over {br.get('n', 0)} weeks: {br.get('skill', np.nan):+.3f}, 90% interval "
          f"[{br['ci90'][0]:+.3f}, {br['ci90'][1]:+.3f}] (base rate {P(br['base_rate'])}) → {'met' if ok_prob else 'not met'}." if br.get("n") else "- (b) no weeks", "",
          "## Ranking: all models (mean Spearman across rated barris)", "",
          X.md_table(pd.concat([summ_w.assign(set="weeks"), summ_c.assign(set="critical (seen before)")])
                     .round(3)[["set", "lead", "model", "windows", "spearman", "top_k_precision", "chance"]]), "",
          X.md_table(pd.DataFrame(rows)), "",
          "## Probabilities", "",
          X.md_table(pd.DataFrame([{"lead": ld, "weeks": b.get("n"), "Brier v3": round(b.get("bs_v3", np.nan), 4),
                                    "Brier climatology": round(b.get("bs_clim", np.nan), 4), "skill": round(b.get("skill", np.nan), 3),
                                    "90% interval": f"[{b['ci90'][0]:+.3f}, {b['ci90'][1]:+.3f}]" if b.get("n") else "–"}
                                   for ld, b in br_by.items()])), "",
          f"Critical windows (seen before), {lead} days: skill {br_c.get('skill', np.nan):+.3f}." if br_c.get("n") else "", "",
          f"Calibration, {lead} days ahead (a forecast of 30% should come true about 30% of the time):", "",
          X.md_table(rel.assign(mean_p=rel["mean_p"].map(P), observed=rel["observed"].map(P))), "",
          f"## v3 in the dashboard: **{'YES, v3 replaces v2' if better else 'no, the dashboard keeps v2'}**", "",
          f"Rule fixed before the run: v3's own verdict met AND, on the critical windows at {lead} days, mean Spearman v3 >= v2 "
          f"(v3 {s_c.get(F3.V3, np.nan):+.3f}, v2 {s_c.get(F2.V2, np.nan):+.3f}).", "",
          (f"Coverage of the extra visitors with {coverage['k']} barris: v3 {coverage['mean']['RADAR v3']:.0%}, v2 {coverage['mean']['RADAR v2']:.0%}, "
           f"usual busiest {coverage['mean']['Static map']:.0%}, best possible {coverage['mean']['Best possible']:.0%}; hotspots found: v3 "
           f"{coverage['hotspots']['RADAR v3']:.0%}, v2 {coverage['hotspots']['RADAR v2']:.0%}." if coverage else ""), "",
          "## Who carries the load (2024)", "",
          f"Crowded days = days at least +{hp}% above the barri's average ordinary day, per year. Three ways to share a tourist-tax "
          "fund among the barris (% of the fund):", "",
          X.md_table(fs.assign(barri=fs["barri"].map(names)).sort_values("residents_x_crowded_pct", ascending=False).head(15)), "",
          "## What drives a week (v3, standardised coefficients)", "",
          X.md_table(coefs.round(3).rename("coefficient").rename_axis("feature").reset_index()), ""]
    if live:
        L += ["## Sealed v3 forecasts", "", f"`live/live_forecasts_v3.csv`, sha256 `{live['sha256']}`: {live['n_weeks']} weeks from "
              f"{live['first_week']} and {live['n_windows']} critical windows, data up to {live['data_end']}. `--seal` records it.", ""]
    L += ["Probabilities, percentages, shares, day counts and ranks only; no visitor counts. Derived from confidential data: "
          "share only as agreed (risk R10).", ""]
    (out / "V3_SHEET.md").write_text("\n".join(L), encoding="utf-8")

    # dashboard payload: weekly forecasts with probabilities, calibration, verdict, load
    weeks = []
    if len(lf):
        r = lf[lf["barri"].isin(set(rated))]
        for t, g in r.groupby("target", sort=False):
            weeks.append({"t": t, "kind": g["kind"].iloc[0], "key": g["key"].iloc[0], "start": str(g["start"].iloc[0]),
                          "end": str(g["end"].iloc[0]), "lead": int(g["lead"].iloc[0]),
                          "ov": {b: round(float(v), 0) for b, v in zip(g["barri"], g["vs_average_pct"])},
                          "p": {b: round(float(v), 2) for b, v in zip(g["barri"], g["p_hotspot"]) if np.isfinite(v)}})
    (out / "v3.json").write_text(json.dumps(X.to_jsonable({
        "mode": args.mode, "config_sha256": cfg_hash, "config_unchanged": clean, "lead": lead, "hotspot_pct": hp,
        "success": success, "rank_vs_b2": rank, "brier": br, "brier_by_lead": br_by, "brier_critical": br_c,
        "spearman_weeks": {m: float(v) for m, v in summ_w[summ_w["lead"] == lead].set_index("model")["spearman"].items()},
        "spearman_critical": {m: float(v) for m, v in summ_c[summ_c["lead"] == lead].set_index("model")["spearman"].items()},
        "reliability": rel.to_dict(orient="records"), "live": live, "forecasts": weeks,
        "coverage": coverage, "better_than_v2": better,
        "_better_rule": "the dashboard uses v3 instead of v2 only if v3's own rule is met (weeks) AND its mean Spearman on the critical windows at the primary lead is at least v2's",
        "load": {"year": 2024, "rows": fs.to_dict(orient="records")}, "runtime_s": round(time.time() - t0, 1)}), indent=2), encoding="utf-8")
    log(f"Ranking on weeks, v3 - last year at {lead} days: {rank.get('mean_diff', np.nan):+.3f} "
        f"[{rank['ci90'][0]:+.3f}, {rank['ci90'][1]:+.3f}]" if rank.get("n") else "No weekly ranking.")
    log(f"Probabilities, Brier skill vs climatology: {br.get('skill', np.nan):+.3f} [{br['ci90'][0]:+.3f}, {br['ci90'][1]:+.3f}]"
        if br.get("n") else "No probabilities.")
    log(f"Verdict: {'SUCCESS' if success else 'NOT MET'}")
    if live:
        log(f"Live v3 forecasts: {live['file']}\n    sha256 {live['sha256']}")
    if args.seal and live:
        seal_v3(live, cfg_hash, args)
    log(f"Done in {time.time() - t0:.0f} s. Read {out / 'V3_SHEET.md'}")
    if not syn:
        log("Derived from confidential Telefonica data: share it only as agreed (risk R10).")


if __name__ == "__main__":
    main()
