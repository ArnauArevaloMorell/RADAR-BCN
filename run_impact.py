"""RADAR-BCN | Do visitor peaks bring more citizen complaints? And do the sealed forecasts already show it?

    python run_impact.py                    # real: Telefonica-derived outputs of run_forecast.py + IRIS (public)
    python run_impact.py --mode synthetic   # FAKE complaints planted on the synthetic forecast outputs

Needs run_forecast.py to have run (same mode). Rules: impact_config.json, fixed before looking at any result.
Writes outputs/<mode>/impact/IMPACT_SHEET.md (read first), impact.json and tables/: correlations, slopes and
percentages only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import impact as IM
import iteration3 as X
import periods as PR

ROOT = Path(__file__).resolve().parent


def log(m=""):
    print(m, flush=True)


def synthetic_iris(alb: pd.DataFrame, live: pd.DataFrame, dates: pd.DataFrame, lead: int, seed: int = 3,
                   elasticity: float = 0.6) -> pd.DataFrame:
    """FAKE IRIS: per barri a base rate per area; inside each window the rate moves with the visitor rise vs the
    average day (actual for past windows, sealed forecast x noise for sealed ones) with the planted elasticity."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", "2026-03-31", freq="D")
    barris = sorted(alb["barri"].unique())
    areas = {"Neteja i residus": 2.0, "Soroll": 0.8, "Convivència i civisme": 0.6, "Mobilitat": 1.5}
    mult = pd.DataFrame(1.0, index=days, columns=barris)
    b = alb[alb["lead"] == lead]
    for t, g in b.groupby("target"):
        if t in dates.index:
            m = (1 + g.set_index("barri")["actual_vs_average_pct"].astype(float).fillna(0) / 100).clip(lower=0.2) ** elasticity
            mult.loc[dates.loc[t, "start"]:dates.loc[t, "end"], m.index] *= m.to_numpy()
    for t, g in live.groupby("target"):
        m = ((1 + g.set_index("barri")["vs_average_pct"].astype(float).fillna(0) / 100).clip(lower=0.2)
             * rng.lognormal(0, 0.1, len(g))) ** elasticity
        mult.loc[pd.Timestamp(g["start"].iloc[0]):pd.Timestamp(g["end"].iloc[0]), m.index] *= m.to_numpy()
    rows = []
    for area, scale in areas.items():
        base = rng.lognormal(np.log(scale), 0.6, len(barris))
        lam = mult.to_numpy() * base[None, :]
        n = rng.poisson(lam)
        d = pd.DataFrame(n, index=days, columns=barris).stack().rename("requests").reset_index()
        d.columns = ["day", "barri", "requests"]
        d = d[d["requests"] > 0]
        d["area"], d["type"] = area, "Incidència"
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out["day"] = out["day"].dt.strftime("%Y-%m-%d")
    return out[["day", "barri", "type", "area", "requests"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    args = ap.parse_args()
    raw = (ROOT / "impact_config.json").read_bytes()
    cfg, cfg_hash = json.loads(raw), hashlib.sha256(raw).hexdigest()
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "impact_config.json"], cwd=ROOT, capture_output=True).returncode == 0
        clean = tracked and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "impact_config.json"], cwd=ROOT).returncode == 0
    except OSError:
        clean = None
    fc = ROOT / "outputs" / args.mode / "forecast"
    need = [fc / "tables" / "alerts_backtest.csv", fc / "live" / "alerts_live.csv"]
    if [p for p in need if not p.exists()]:
        log("Run `python run_forecast.py" + (" --mode synthetic" if args.mode == "synthetic" else "") + "` first."); sys.exit(1)
    alb = pd.read_csv(need[0], dtype={"barri": str})
    live = pd.read_csv(need[1], dtype={"barri": str})
    pcfg = PR.load_config(ROOT / "periods_config.json")
    cal = PR.load_calendar(ROOT / pcfg["calendar"])
    w = PR.windows(cal)
    w["target"] = w["key"] + "_" + w["year"].astype(str)
    dates = w.drop_duplicates("target").set_index("target")[["start", "end"]]
    names = pd.read_csv(ROOT / pcfg["paths"]["population"], dtype=str).drop_duplicates("neighbourhood_code") \
        .set_index("neighbourhood_code")["neighbourhood_name"]
    out = ROOT / "outputs" / args.mode / "impact"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    L0 = cfg["lead"]
    if args.mode == "synthetic":
        iris = synthetic_iris(alb, live, dates, L0)
    else:
        path = ROOT / cfg["iris_file"]
        if not path.exists():
            log(f"Missing {path}: run `python open_data.py --step aggregate` with the IRIS files in data/open_raw/iris/."); sys.exit(1)
        iris = pd.read_csv(path, dtype={"barri": str, "type": str, "area": str}, keep_default_na=False)
    iris["day"] = pd.to_datetime(iris["day"])
    iris["requests"] = iris["requests"].astype(int)
    iris, mapping = IM.categorise(iris, cfg)
    mapping.to_csv(out / "tables" / "iris_areas_to_categories.csv", index=False)
    last_day = iris["day"].max()
    log(f"Impact · mode={args.mode} · IRIS {iris['day'].min():%Y-%m-%d} to {last_day:%Y-%m-%d}, "
        f"{int(iris['requests'].sum())} located requests")

    b = alb[alb["lead"] == L0]
    res, sheet_rows, el_rows = {}, [], []
    cats = ["tourism_sensitive"] + list(cfg["categories"]) + ["all"]
    for cat in cats:
        if int(iris.loc[iris[cat], "requests"].sum()) == 0:
            sheet_rows.append({"category": cat, "windows": 0, "mean Spearman (actual visitors vs complaints)": "no IRIS area matched",
                               "90% interval": "", "+10% visitors -> complaints": ""})
            res[cat] = {"windows": 0, "mean_spearman": np.nan, "ci90": [np.nan, np.nan], "elasticity": IM.elasticity(pd.DataFrame()),
                        "sealed": []}
            continue
        M = IM.daily_matrix(iris, cat)
        p = IM.pairs(b, M, dates, cfg, "actual_vs_average_pct")
        sp = IM.per_window_spearman(p)
        el = IM.elasticity(p)
        res[cat] = {"windows": int(len(sp)), "mean_spearman": float(sp.mean()) if len(sp) else np.nan,
                    "ci90": IM.boot_mean(sp), "elasticity": el}
        if cat == cfg["primary_category"]:
            sp.rename("spearman").round(3).to_csv(out / "tables" / "q1_spearman_by_window.csv")
            res["_pairs_primary"] = p
        # sealed windows ending before the last IRIS day
        lv = live[pd.to_datetime(live["end"]) <= last_day]
        ps = IM.pairs(lv.assign(level=lv["level"]), M, dates, cfg, "vs_average_pct") if len(lv) else pd.DataFrame()
        sealed = []
        if len(ps):
            conf = lv.drop_duplicates("target").set_index("target")["confidence"]
            for t, g in ps.groupby("target", sort=False):
                top = g.sort_values("x", ascending=False)
                sealed.append({"window": t, "confidence": conf.get(t, ""), "barris": int(len(g)),
                               "spearman": IM._spearman(g["x"], g["u"]),
                               "complaints_top10_forecast_pct": float((np.exp(top.head(10)["u"].mean()) - 1) * 100),
                               "complaints_rest_pct": float((np.exp(top.iloc[10:]["u"].mean()) - 1) * 100)})
        res[cat]["sealed"] = sealed
        sheet_rows.append({"category": cat, "windows": res[cat]["windows"],
                           "mean Spearman (actual visitors vs complaints)": round(res[cat]["mean_spearman"], 3),
                           "90% interval": f"[{res[cat]['ci90'][0]:+.3f}, {res[cat]['ci90'][1]:+.3f}]",
                           "+10% visitors -> complaints": f"{el['plus10_pct']:+.1f}% [{el['plus10_ci90'][0]:+.1f}, {el['plus10_ci90'][1]:+.1f}]"})
    prim = res[cfg["primary_category"]]
    q1_ok = bool(prim["windows"] >= 5 and prim["ci90"][0] > 0)

    # sheet
    L = [f"# Impact on residents · IRIS citizen requests ({args.mode} data)", ""]
    if args.mode == "synthetic":
        L += ["> **SYNTHETIC: complaints planted to rise with visitors (elasticity 0.6). Nothing here is a finding.**", ""]
    L += [f"Rules: `impact_config.json` fixed on {cfg['fixed_on']} (sha256 {cfg_hash[:12]}"
          + ("" if clean is None else ", unchanged since the last commit" if clean else ", **not committed or MODIFIED**") + "). "
          f"IRIS {iris['day'].min():%d %b %Y} to {last_day:%d %b %Y}. Complaint uplift = requests per day in the window vs the "
          f"{cfg['baseline_days']} days before it; visitor rise = vs the barri's average day.", "",
          f"## 1 · Do visitors drive complaints? **{'YES' if q1_ok else 'NOT SHOWN'}** ({cfg['primary_category']})", "",
          f"Mean Spearman over {prim['windows']} windows of 2024-2025 between the actual visitor rise and the complaint "
          f"uplift across barris: **{prim['mean_spearman']:+.3f}**, 90% interval [{prim['ci90'][0]:+.3f}, {prim['ci90'][1]:+.3f}].", "",
          "## 2 · How much? (all categories)", "", X.md_table(pd.DataFrame(sheet_rows)), "",
          "Slope with one intercept per window, so city-wide seasonality (e.g. summer) is removed: it compares barris "
          "within the same window.", ""]
    S = prim["sealed"]
    L += [f"## 3 · Early check of the sealed forecasts with IRIS (windows ending by {last_day:%d %b %Y})", ""]
    if S:
        L += [X.md_table(pd.DataFrame(S).round(3)), "",
              "Spearman between the SEALED forecast rise vs the average day and the complaint uplift across barris; "
              "complaints in the 10 barris forecast to rise most vs the rest. "
              + ("Interpret with question 1: it succeeded, so complaints are a valid proxy." if q1_ok else
                 "Question 1 did not succeed, so this check is not interpretable as a forecast score."), ""]
    else:
        L += ["No sealed window ends before the last IRIS day.", ""]
    mp = mapping.copy()
    L += ["## IRIS areas (and elements) in each category: the 40 largest", "",
          X.md_table(mp.head(40).assign(**{c: mp[c].map({True: "✓", False: ""}) for c in cfg["categories"]})), "",
          "Ratios, correlations and percentages only. IRIS is public (CC BY 4.0); the visitor side is derived from "
          "confidential data: share only as agreed (risk R10).", ""]
    (out / "IMPACT_SHEET.md").write_text("\n".join(L), encoding="utf-8")
    res.pop("_pairs_primary", None)
    (out / "impact.json").write_text(json.dumps(X.to_jsonable({"mode": args.mode, "config_sha256": cfg_hash,
                                                                 "q1_success": q1_ok, "results": res,
                                                                 "iris_last_day": f"{last_day:%Y-%m-%d}"}), indent=2), encoding="utf-8")
    log(f"Question 1 ({cfg['primary_category']}): {'YES' if q1_ok else 'NOT SHOWN'} · mean Spearman {prim['mean_spearman']:+.3f} "
        f"[{prim['ci90'][0]:+.3f}, {prim['ci90'][1]:+.3f}] · +10% visitors -> {prim['elasticity']['plus10_pct']:+.1f}% complaints")
    log(f"Read {out / 'IMPACT_SHEET.md'}")


if __name__ == "__main__":
    main()
