"""RADAR-BCN | Peak forecast backtest: can we tell, weeks ahead, which barris will rise most in the next critical window?

    python run_forecast.py --check            # are the input files in place?
    python run_forecast.py                    # real data, locally only (risk R10); about a minute
    python run_forecast.py --mode synthetic   # FAKE data, checks the code end to end

Settings and the success rule: forecast_config.json, fixed before any real run. Method: forecast.py.
Writes outputs/<mode>/forecast/FORECAST_SHEET.md (read first), forecast.json, tables/ and figures/:
log uplifts, percentages, ranks and correlations only, no visitor counts.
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

import actions as A
import codes as C
import forecast as F
import iteration3 as X
import periods as PR
import spillover as sp
import tourism as TM

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "forecast_config.json"
pct = lambda v: (np.exp(v) - 1) * 100


def log(m=""):
    print(m, flush=True)


def committed_unchanged(path: Path):
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path.name], cwd=ROOT, capture_output=True).returncode == 0
        return tracked and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path.name], cwd=ROOT).returncode == 0
    except OSError:
        return None


def run_definition(td_b, td_c, pop, cal, cat_days, visitors: str, cfg: dict) -> dict:
    tb, tc = PR.filter_visitors(td_b, visitors), PR.filter_visitors(td_c, visitors)
    b, c = PR.daily_panel(tb, tc, pop)
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    p = F.make_panel(b, c, cat, pop)
    tg = F.targets(PR.windows(cal), p.days[0], p.days[-1])
    ex = pd.concat([F.examples(p, tg, L, cfg["anchor_days"], cfg["min_window_coverage"]) for L in cfg["leads_days"]],
                   ignore_index=True)
    bt = F.backtest(ex, cfg["eval_years"], cfg["ridge_alpha"], tuple(cfg["eval_kinds"]))
    eligible = [x for x in p.barris if p.pop.get(x, 0) >= PR.MIN_POP]
    sc = F.score(bt, eligible, cfg["top_k"])
    return {"panel": p, "examples": ex, "backtest": bt, "scores": sc, "summary": F.summary(sc), "eligible": eligible}


# =========================================================================== figures
def fig_windows(sc: pd.DataFrame, lead: int, path):
    plt = X._plt()
    s = sc[sc["lead"] == lead].pivot_table(index="target", columns="model", values="spearman")
    order = sc[sc["lead"] == lead].drop_duplicates("target").sort_values(["kind", "target"])["target"]
    s = s.reindex(order)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(s) + 1)))
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["RADAR"], height=0.38, color=X.BLUE, label="RADAR")
    ax.barh(y - 0.2, s["B2 own last year"], height=0.38, color=X.BASE, label="B2 own last year")
    ax.set_yticks(y); ax.set_yticklabels(s.index, fontsize=8); ax.invert_yaxis()
    ax.axvline(0, color=X.INK2, lw=0.8)
    X._style(ax, "x")
    ax.set_xlabel("Spearman across barris: predicted vs actual uplift", color=X.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"Who rises most, {lead} days ahead: each critical window 2024-2025", loc="left", fontsize=10, color=X.INK)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=X.SURFACE); plt.close(fig)


def fig_scatter(bt: pd.DataFrame, target: str, lead: int, eligible, names, path, synthetic: bool):
    plt = X._plt()
    g = bt[(bt["target"] == target) & (bt["lead"] == lead) & bt["barri"].isin(eligible)].dropna(subset=["y"])
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.scatter(pct(g["RADAR"]), pct(g["y"]), s=18, color=X.BLUE, alpha=0.8)
    lo, hi = min(pct(g["RADAR"]).min(), pct(g["y"]).min()), max(pct(g["RADAR"]).max(), pct(g["y"]).max())
    ax.plot([lo, hi], [lo, hi], color=X.GRAY, lw=0.8, ls=(0, (3, 3)))
    for _, r in g.nlargest(6, "RADAR").iterrows():
        ax.annotate(names.get(r["barri"], r["barri"]), (pct(r["RADAR"]), pct(r["y"])), fontsize=7, color=X.INK2,
                    xytext=(3, 3), textcoords="offset points")
    X._style(ax, "both")
    ax.set_xlabel(f"forecast uplift, {lead} days ahead (%)", color=X.INK2, fontsize=9)
    ax.set_ylabel("actual uplift (%)", color=X.INK2, fontsize=9)
    ax.set_title(f"{target}: forecast vs actual, per barri" + (" · SYNTHETIC" if synthetic else ""), loc="left",
                 fontsize=10, color=X.INK)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=X.SURFACE); plt.close(fig)


# =========================================================================== live forecasts and seal
def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip() != ""
        return head, dirty
    except OSError:
        return "", True


def live_block(prim: dict, cal: pd.DataFrame, cfg: dict, names, out_dir: Path, args) -> dict:
    lc = json.loads((ROOT / "live_config.json").read_text(encoding="utf-8"))
    p = prim["panel"]
    wins = PR.windows(cal)
    future = F.live_targets(wins, p.days[-1], lc["horizon_end"])
    unverified = future.loc[future.get("check", pd.Series("", index=future.index)) == "verify", "target"].tolist()
    if args.exclude_unverified:
        future = future[~future["target"].isin(unverified)]
    if future.empty:
        return {"sheet": [], "n_windows": 0}
    log(f"    live forecasts for {len(future)} windows after {p.days[-1]:%Y-%m-%d}" +
        (f" ({len(unverified)} with dates to verify: {', '.join(unverified)})" if unverified else ""))
    past = F.targets(wins, p.days[0], p.days[-1])
    # expected accuracy at long leads (exploratory: these leads were not part of the fixed backtest)
    # same anchor rule as the live forecasts (latest ordinary days when the cutoff sits inside a period), every lead
    leads = sorted(set(cfg["leads_days"]) | set(lc["check_leads_days"]))
    exL = pd.concat([F.examples(p, past, L, cfg["anchor_days"], cfg["min_window_coverage"], fallback=True) for L in leads],
                    ignore_index=True)
    scL = F.score(F.backtest(exL, cfg["eval_years"], cfg["ridge_alpha"], tuple(cfg["eval_kinds"])), prim["eligible"], cfg["top_k"])
    acc = F.summary(scL)
    acc = acc[acc["model"].isin(["RADAR", "B2 own last year"])].pivot_table(index="lead", columns="model", values="spearman")
    lf = F.live_forecast(p, past, future, cfg["anchor_days"], cfg["min_window_coverage"], cfg["ridge_alpha"])
    elig = set(prim["eligible"])
    lf["name"] = lf["barri"].map(names)
    lf["eligible"] = lf["barri"].isin(elig)
    lf["forecast_pct"] = pct(lf["radar"]).round(lc["decimals"])
    lf["seasonal_naive_pct"] = pct(lf["b2"]).round(lc["decimals"])
    qf = F.quality_flags(p, lc["quality_max_ratio"])
    qf.assign(name=qf["barri"].map(names)).round(1).to_csv(out_dir.parent / "tables" / "data_quality_flags.csv", index=False)
    lf["quality_flag"] = lf["barri"].isin(set(qf["barri"]))
    rated = lf["eligible"] & ~lf["quality_flag"]
    lf["rank"] = lf[rated].groupby("target")["forecast_pct"].rank(ascending=False, method="first")
    lf = lf.sort_values(["start", "target", "barri"])
    cols = ["target", "key", "kind", "start", "end", "lead", "barri", "name", "eligible", "host", "has_last_year",
            "quality_flag", "model_used", "forecast_pct", "seasonal_naive_pct", "rank"]
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "live_forecasts.csv"
    lf[cols].to_csv(f, index=False, float_format=f"%.{lc['decimals']}f", lineterminator="\n", encoding="utf-8")
    digest = sha(f)
    near = lambda L: acc.index[np.argmin(np.abs(acc.index.to_numpy() - L))]
    rows = []
    for t, g in lf.groupby("target", sort=False):
        L = int(g["lead"].iloc[0]); n = near(L)
        top = g[g["rank"].notna()].nsmallest(5, "rank")
        rho = float(acc.loc[n, "RADAR"])
        conf = "high" if rho >= lc["confidence"]["high"] else "medium" if rho >= lc["confidence"]["medium"] else "low"
        rows.append({"window": t, "dates": f"{g['start'].iloc[0]} - {g['end'].iloc[0]}", "days ahead": L,
                     "model": g["model_used"].iloc[0].split(" ")[0],
                     "expected Spearman": round(rho, 2), "tested at (days)": int(n), "confidence": conf,
                     "top 5 forecast risers": "; ".join(f"{a} ({b:+.0f}%)" for a, b in zip(top["name"], top["forecast_pct"]))})
    sheet = ["## Sealed forecasts: every critical window from the data end to " + lc["horizon_end"], "",
             f"Forecast from data up to {p.days[-1]:%d %b %Y} only. Each % is the barri's forecast uplift over its latest "
             "ordinary level (its last 28 ordinary days, mostly June 2025); the rank inside each window is what the backtest "
             f"scores. File `live/live_forecasts.csv`, sha256 `{digest}`. "
             "`python run_forecast.py --seal` records this fingerprint in SEALED_FORECASTS.md; anyone with the data can "
             "check out that commit, rerun and get the same fingerprint, then score the forecasts on the real windows.", "",
             X.md_table(pd.DataFrame(rows)), "",
             "Expected accuracy by lead, with the anchor rule of the sealed forecasts (mean Spearman over the 2024-2025 windows; "
             "exploratory, not the fixed backtest above):", "",
             X.md_table(acc.round(3).reset_index()), "",
             f"**Data quality.** {len(qf)} barris change their level relative to the city by more than "
             f"{lc['quality_max_ratio']:g}x between the same month of two years; such a jump is a break in the data, not "
             "tourism. They stay in the file (`quality_flag`) but are left out of every ranking.", ""]
    if len(qf):
        sheet += [X.md_table(qf.assign(barri=qf["barri"].map(names)).round(0)), ""]
    sheet += [
    ]
    if unverified and not args.exclude_unverified:
        sheet += [f"Dates still to verify before sealing: {', '.join(unverified)} (calendar column `check`).", ""]
    return {"sheet": sheet, "n_windows": int(lf["target"].nunique()), "file": str(f), "sha256": digest,
            "windows": lf.drop_duplicates("target")[["target", "start", "end", "lead"]].astype(str).to_dict(orient="records"),
            "unverified": unverified, "data_end": f"{p.days[-1]:%Y-%m-%d}", "quality_flagged": sorted(qf["barri"]),
            "confidence": {r["window"]: r["confidence"] for r in rows},
            "accuracy_by_lead": {int(k): round(float(v), 3) for k, v in acc["RADAR"].items()},
            "accuracy_by_lead_last_year": {int(k): round(float(v), 3) for k, v in acc["B2 own last year"].items()},
            "_lf": lf, "_qf": qf}


def seal(live: dict, cfg_hash: str, args):
    if args.mode != "real":
        log("Not sealed: only real-data forecasts are sealed."); return
    if not live.get("sha256"):
        log("Not sealed: no live forecasts."); return
    if live["unverified"] and not args.exclude_unverified:
        log("Not sealed: some windows still have dates to verify. Fix them in the calendar (check = ok) or rerun with "
            "--exclude-unverified."); return
    head, dirty = git_head()
    if dirty or not head:
        log("Not sealed: commit your changes first, so the seal points at the exact code that made the forecasts."); return
    cal_sha = sha(ROOT / "data" / "public" / "calendar_bcn_2023_2025.csv")[:12]
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    block = [f"## Sealed {stamp}", "",
             f"- sha256 of `outputs/real/forecast/live/live_forecasts.csv`: `{live['sha256']}`",
             f"- code commit `{head}` · forecast_config sha256 `{cfg_hash[:12]}` · calendar sha256 `{cal_sha}` · data up to {live['data_end']}",
             f"- {live['n_windows']} windows: " + ", ".join(f"{w['target']} ({w['start']} to {w['end']}, {w['lead']} days ahead)"
                                                         for w in live["windows"])]
    if live.get("quality_flagged") is not None:
        block += [f"- data-quality flags (left out of rankings): {', '.join(live['quality_flagged']) or 'none'}"]
    if getattr(args, "seal_note", ""):
        block += [f"- note: {args.seal_note}"]
    block += [""]
    path = ROOT / "SEALED_FORECASTS.md"
    head_txt = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(head_txt.rstrip("\n") + "\n\n" + "\n".join(block), encoding="utf-8")
    log(f"Sealed. Fingerprint added to {path.name}: commit and push it (it holds no numbers, only the fingerprint).")


# =========================================================================== alert levels and insights
def alerts_block(prim: dict, live: dict, names, out: Path, cfg: dict) -> dict:
    acfg = json.loads((ROOT / "action_config.json").read_text(encoding="utf-8"))
    p, bt = prim["panel"], prim["backtest"]
    qf = live.get("_qf")
    if qf is None:
        lc = json.loads((ROOT / "live_config.json").read_text(encoding="utf-8"))
        qf = F.quality_flags(p, lc["quality_max_ratio"])
    rated = set(prim["eligible"]) - set(qf["barri"])
    tab = out / "tables"
    nm = lambda s: s.map(names)
    ctx = lambda d: [A.context(k, key, h) for k, key, h in zip(d["kind"], d["key"], d["host"])]

    # backtest: forecast levels (every lead), actual levels, usual suspects
    fb = A.assign(bt, "RADAR", rated, acfg)
    ab = A.assign(bt, "y", rated, acfg)[["target", "lead", "barri", "level", "rise_vs_city_pp", "vs_average_pct"]] \
        .rename(columns={"level": "actual_level", "rise_vs_city_pp": "actual_rise_vs_city_pp", "vs_average_pct": "actual_vs_average_pct"})
    sb = A.assign(bt, None, rated, acfg)[["target", "lead", "barri", "level"]].rename(columns={"level": "usual_suspects_level"})
    alb = fb.merge(ab, on=["target", "lead", "barri"]).merge(sb, on=["target", "lead", "barri"])
    alb["context"] = ctx(alb)
    alb.assign(name=nm(alb["barri"]))[["target", "kind", "year", "lead", "barri", "name", "context", "level", "actual_level",
                                       "usual_suspects_level", "peak_pct", "surge_pct", "rise_vs_city_pp", "actual_rise_vs_city_pp",
                                       "vs_average_pct", "actual_vs_average_pct"]] \
        .round(3).to_csv(tab / "alerts_backtest.csv", index=False)
    v = A.validate(bt, rated, acfg)
    if v["n_windows"]:
        v["per_window"].to_csv(tab / "alerts_validation_by_window.csv", index=False)
    L0 = acfg["validation"]["lead"]
    b14 = alb[alb["lead"] == L0]
    caught = b14[b14["level"].isin(A.ALERT) & b14["actual_level"].isin(A.ALERT) & ~b14["usual_suspects_level"].isin(A.ALERT)]
    observed = A.recurring(ab[ab["lead"] == L0].rename(columns={"actual_level": "level"}), 0.5)

    # sealed windows
    lf = live.get("_lf")
    all_live, beyond_live = pd.DataFrame(), pd.DataFrame()
    if lf is not None and len(lf):
        conf = live.get("confidence", {})
        fl = A.assign(lf, "radar", rated, acfg)
        sl = A.assign(lf, None, rated, acfg)[["target", "barri", "level"]].rename(columns={"level": "usual_suspects_level"})
        all_live = fl.merge(sl, on=["target", "barri"])
        all_live["context"] = ctx(all_live)
        all_live["confidence"] = all_live["target"].map(conf)
        all_live["provisional"] = all_live["confidence"].eq("low")
        all_live.assign(name=nm(all_live["barri"]))[["target", "kind", "start", "end", "lead", "confidence", "provisional", "barri",
                                                     "name", "context", "level", "usual_suspects_level", "peak_pct", "surge_pct",
                                                     "rise_vs_city_pp", "vs_average_pct"]].round(3).to_csv(out / "live" / "alerts_live.csv", index=False)
        beyond_live = all_live[all_live["level"].isin(A.ALERT) & ~all_live["usual_suspects_level"].isin(A.ALERT)
                               & ~all_live["provisional"]]
    # sheet
    S = ["## Alert levels and recommended measures", "",
         f"Rules in `action_config.json` ({acfg['fixed_on']}). {acfg['principle']} {acfg['_levels']} "
         "'vs its average day' compares the window with the barri's ordinary days in the year before the forecast date. "
         f"Load and surge are percentiles among the {len(rated)} rated barris (>= 5,000 residents, no data break). "
         "Version 1 and its results are kept in `action_config.json` (history).", ""]
    if v["n_windows"]:
        sm = v["summary"]
        S += [f"### Do the alerts work? {v['n_windows']} windows of 2024-2025, {L0} days ahead", "",
              "Forecast PREPARE+ACT vs the PREPARE+ACT the actual outcome gives. *New hotspots* = actual alerts outside the usual "
              "suspects (the 25% most loaded barris, what a static map would alert).", "",
              X.md_table(pd.DataFrame([{"alerts from": m, "alerts per window": round(d["alerts_per_window"], 1),
                                        "precision": f"{d['precision']:.0%}", "recall": f"{d['recall']:.0%}",
                                        "new hotspots caught": f"{d['new_hits']} of {d['new_hotspots']} ({d['new_recall']:.0%})"}
                                       for m, d in sm.items()])), "",
              f"New-hotspot recall, RADAR minus last year: 90% bootstrap interval over windows "
              f"[{v['new_recall_radar_minus_last_year_ci90'][0]:+.0%}, {v['new_recall_radar_minus_last_year_ci90'][1]:+.0%}].", ""]
    if len(caught):
        c = caught.assign(name=nm(caught["barri"]))
        S += [f"### Hotspots RADAR flagged {L0} days ahead that a static map would have missed (and that did happen)", "",
              X.md_table(c.sort_values(["target", "actual_vs_average_pct"], ascending=[True, False])
                         [["target", "name", "level", "actual_level", "vs_average_pct", "actual_vs_average_pct"]]
                         .rename(columns={"target": "window", "name": "barri", "level": "forecast level", "actual_level": "actual level",
                                          "vs_average_pct": "forecast vs its average day (%)", "actual_vs_average_pct": "actual vs its average day (%)"})
                         .round(1)), ""]
    if len(observed):
        S += ["### Recurring hotspots: barris at PREPARE or ACT in at least half of the 2024-2025 windows (actual)", "",
              X.md_table(observed.assign(barri=nm(observed["barri"]), share=(observed["share"] * 100).round(0))
                         .rename(columns={"share": "% of windows"})), ""]
    if len(all_live):
        rows = []
        for t, g in all_live.groupby("target", sort=False):
            pick = lambda lvl: ", ".join(nm(g.loc[g["level"] == lvl].sort_values("peak_pct", ascending=False)["barri"]))
            rows.append({"window": t, "confidence": g["confidence"].iloc[0] + (" (provisional)" if g["provisional"].iloc[0] else ""),
                         "ACT": pick("act") or "–", "PREPARE": pick("prepare") or "–", "WATCH": len(g[g["level"] == "watch"])})
        S += ["### Sealed windows: alerts", "", X.md_table(pd.DataFrame(rows)), ""]
        if len(beyond_live):
            S += ["Beyond the usual suspects in the sealed windows (medium or high confidence): " +
                  "; ".join(f"{t}: {', '.join(nm(g['barri']))}" for t, g in beyond_live.groupby("target", sort=False)) + ".", ""]
    return {"sheet": S, "rated": len(rated),
            "validation": {"n_windows": v["n_windows"], "lead": L0, "summary": v.get("summary"),
                           "new_recall_ci90": v.get("new_recall_radar_minus_last_year_ci90")},
            "caught_beyond_usual": int(len(caught))}


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--periods-config", default="periods_config.json")
    ap.add_argument("--seal", action="store_true",
                    help="record the fingerprint of the live forecasts in SEALED_FORECASTS.md (real mode, committed code)")
    ap.add_argument("--seal-note", default="", help="one line saved with the seal (e.g. why a new seal supersedes an earlier one)")
    ap.add_argument("--exclude-unverified", action="store_true",
                    help="leave out future windows whose dates are still marked verify in the calendar")
    args = ap.parse_args()
    t0 = time.time()
    raw = CONFIG.read_bytes()
    cfg, cfg_hash, clean = json.loads(raw), hashlib.sha256(raw).hexdigest(), committed_unchanged(CONFIG)
    pcfg = PR.load_config(args.periods_config)
    paths = dict(pcfg["paths"])
    syn = args.mode == "synthetic"
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(pcfg["calendar"])
    out = ROOT / "outputs" / args.mode / "forecast"
    if syn:
        from make_synthetic_daily import write_synthetic_daily
        paths.update(write_synthetic_daily(out / "_inputs", pop, cal))
    miss = [f"{k}: {paths[k]}" for k in ("tourism_zip", "codemap") if not Path(paths[k]).exists()]
    if miss:
        log("Missing input files:\n  " + "\n  ".join(miss)); sys.exit(1)
    log("Inputs in place.")
    if args.check:
        return
    tab, figd = out / "tables", out / "figures"
    for d in (tab, figd):
        d.mkdir(parents=True, exist_ok=True)

    log(f"RADAR peak forecast · mode={args.mode} · config {cfg_hash[:12]}")
    cmap = C.load_codemap(paths["codemap"])
    td_b, td_c = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    defs = [cfg["visitors_primary"]] + [v for v in cfg["visitors_sensitivity"] if v != cfg["visitors_primary"]]
    R = {}
    for v in defs:
        t1 = time.time()
        R[v] = run_definition(td_b, td_c, pop, cal, None, v, cfg)
        n = R[v]["scores"]["target"].nunique()
        log(f"    visitors = {v:13s} {n} windows backtested in {time.time() - t1:.0f} s")

    prim, lead = R[cfg["visitors_primary"]], cfg["primary_lead_days"]
    sc, bt, summ = prim["scores"], prim["backtest"], prim["summary"]
    pr = F.paired(sc, "RADAR", "B2 own last year", lead)
    s_l = summ[summ["lead"] == lead].set_index("model")
    radar_rho = float(s_l.loc["RADAR", "spearman"]) if "RADAR" in s_l.index else np.nan
    b2_rho = float(s_l.loc["B2 own last year", "spearman"]) if "B2 own last year" in s_l.index else np.nan
    success = bool(pr.get("n", 0) and radar_rho > 0 and radar_rho > b2_rho and pr["ci90"][0] > 0)

    # what drives the peaks: RADAR fitted on every finished window at the primary lead
    exl = prim["examples"][prim["examples"]["lead"] == lead]
    coefs = F.Radar(cfg["ridge_alpha"]).fit(exl.dropna(subset=["y", "y_city"])).coefficients()

    # tables (ratios only)
    sc.round(4).to_csv(tab / "scores_by_window.csv", index=False)
    summ.round(4).to_csv(tab / "summary_by_lead.csv", index=False)
    pt = bt.assign(name=bt["barri"].map(names), actual_pct=pct(bt["y"]),
                   **{f"{m}_pct": pct(bt[m]) for m in F.MODELS})
    pt[["target", "kind", "year", "lead", "barri", "name", "host", "actual_pct"] + [f"{m}_pct" for m in F.MODELS]] \
        .round(2).to_csv(tab / "predictions_uplift_pct.csv", index=False)
    coefs.round(4).rename("standardised_coefficient").to_csv(tab / "radar_coefficients.csv")
    sens = pd.concat([R[v]["summary"].assign(visitor_definition=v) for v in defs], ignore_index=True)
    sens.round(4).to_csv(tab / "sensitivity_visitors.csv", index=False)

    # figures
    fig_windows(sc, lead, figd / "radar_vs_baseline_by_window.png")
    show = next((t for t in ("summer_2025", "summer_2024", "easter_2025") if t in set(sc["target"])), None)
    if show:
        fig_scatter(bt, show, lead, prim["eligible"], names, figd / f"forecast_vs_actual_{show}.png", syn)

    # live (sealed) forecasts for the windows after the data end
    live = live_block(prim, cal, cfg, names, out / "live", args)
    alerts = alerts_block(prim, live, names, out, cfg)

    # sheet
    L = [f"# RADAR peak forecast · backtest ({args.mode} data)", ""]
    if syn:
        L += ["> **SYNTHETIC DATA. The generator plants the answer; nothing below is a finding.**", ""]
    L += [f"Settings and success rule: `forecast_config.json` fixed on {cfg['fixed_on']} (sha256 {cfg_hash[:12]}"
          + ("" if clean is None else ", unchanged since the last commit" if clean else
             ", **not committed or MODIFIED since the last commit: record why in the Follow-up Register**") + ").", "",
          f"**Question.** Standing {lead} days before a critical window (Easter, summer, Christmas, an event), which barris "
          "will rise most above their current level? Each 2024-2025 window is forecast with models fitted only on windows "
          "that had ended by then.", "",
          f"## Verdict (visitors = {cfg['visitors_primary']}, {lead} days ahead): **{'SUCCESS' if success else 'NOT MET'}**", "",
          f"- RADAR mean Spearman {radar_rho:+.3f} vs B2 (own last year) {b2_rho:+.3f} over {pr.get('n', 0)} windows.",
          f"- RADAR minus B2: {pr.get('mean_diff', np.nan):+.3f}, 90% bootstrap interval "
          f"[{pr.get('ci90', [np.nan, np.nan])[0]:+.3f}, {pr.get('ci90', [np.nan, np.nan])[1]:+.3f}]; RADAR better in "
          f"{pr.get('wins', 0)} windows, worse in {pr.get('losses', 0)}.", "",
          "## All models and lead times", "",
          "Spearman = who rises most (0 = no ranking). Error = mean absolute error of the uplift, in % of the level. "
          f"Top-{cfg['top_k']} = share of the predicted top risers that were real top risers (chance in the last column).", ""]
    t = summ.assign(error_pct=pct(summ["mae"])).round(3)[["lead", "model", "windows", "spearman", "error_pct", "top_k_precision", "chance"]]
    L += [X.md_table(t), ""]
    L += ["## RADAR against each baseline, by lead", ""]
    rows = []
    for ld in cfg["leads_days"]:
        for base in ("B2 own last year", "B1 city last year"):
            q = F.paired(sc, "RADAR", base, ld)
            if q.get("n"):
                rows.append({"lead": ld, "vs": base, "windows": q["n"], "mean diff": round(q["mean_diff"], 3),
                             "90% interval": f"[{q['ci90'][0]:+.3f}, {q['ci90'][1]:+.3f}]", "wins": q["wins"], "losses": q["losses"]})
    L += [X.md_table(pd.DataFrame(rows)) if rows else "n/a", ""]
    L += [f"## Each window, {lead} days ahead", ""]
    w = sc[sc["lead"] == lead].pivot_table(index=["kind", "target"], columns="model", values="spearman").round(3)
    w["training windows"] = sc[(sc["lead"] == lead) & (sc["model"] == "RADAR")].set_index(["kind", "target"])["n_train_windows"]
    L += [X.md_table(w.reset_index()[["kind", "target", "B2 own last year", "RADAR", "training windows"]]), ""]
    L += ["## By window type", "", X.md_table(sc[sc["lead"] == lead].groupby(["kind", "model"])["spearman"].mean()
                                                 .unstack().round(3).reset_index()), ""]
    L += [f"## Sensitivity: other visitor definitions ({lead} days ahead, mean Spearman; reported, not used to choose)", "",
          X.md_table(sens[sens["lead"] == lead].pivot_table(index="visitor_definition", columns="model", values="spearman")
                     .round(3).reset_index()), ""]
    L += ["## What drives a barri's peak (RADAR barri part, standardised coefficients, all finished windows)", "",
          X.md_table(coefs.round(3).rename("coefficient").rename_axis("feature").reset_index()), "",
          "ly_rel = the barri's uplift beyond the city in the same window last year (by window type: week, period, event); "
          "trend_rel = recent change vs last year beyond the city; intl_c, weekend_c = international share and weekend "
          "profile vs the other barris; host = the event is in the barri.", ""]
    if show:
        g = bt[(bt["target"] == show) & (bt["lead"] == lead) & bt["barri"].isin(prim["eligible"])].dropna(subset=["y"])
        top_true = set(g.nlargest(cfg["top_k"], "y")["barri"])
        top = g.nlargest(cfg["top_k"], "RADAR")
        L += [f"## Example: {show}, top {cfg['top_k']} forecast risers {lead} days ahead (✓ = real top {cfg['top_k']})", "",
              X.md_table(pd.DataFrame({"barri": top["barri"].map(names), "forecast %": pct(top["RADAR"]).round(1),
                                       "actual %": pct(top["y"]).round(1),
                                       "real top": ["✓" if x in top_true else "" for x in top["barri"]]})), ""]
    L += live["sheet"]
    L += alerts["sheet"]
    L += ["Percentages, correlations and ranks only; no visitor counts. Derived from confidential data: share only as "
          "agreed (risk R10).", ""]
    (out / "FORECAST_SHEET.md").write_text("\n".join(L), encoding="utf-8")
    (out / "forecast.json").write_text(json.dumps(X.to_jsonable({
        "mode": args.mode, "config_sha256": cfg_hash, "config_unchanged": clean, "success": success,
        "radar_spearman": radar_rho, "b2_spearman": b2_rho, "paired_vs_b2": pr, "coefficients": coefs.to_dict(),
        "live": {k: v for k, v in live.items() if k != "sheet" and not k.startswith("_")},
        "alerts": {k: v for k, v in alerts.items() if k != "sheet"},
        "runtime_s": round(time.time() - t0, 1)}), indent=2), encoding="utf-8")
    if live.get("sha256"):
        log(f"Live forecasts for {live['n_windows']} windows: {live['file']}\n    sha256 {live['sha256']}")
    if args.seal:
        seal(live, cfg_hash, args)
    log(f"\nDone in {time.time() - t0:.0f} s. Verdict: {'SUCCESS' if success else 'NOT MET'}. Read {out / 'FORECAST_SHEET.md'}")
    if not syn:
        log("Derived from confidential Telefonica data: share it only as agreed (risk R10).")


if __name__ == "__main__":
    main()
