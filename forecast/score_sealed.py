"""RADAR-BCN | Score the sealed forecasts on data we have never seen (for Telefónica, or anyone with newer data).

    python -m forecast.score_sealed                    # real: Smart Steps files in data/telefonica/ that run past 31 Aug 2025
    python -m forecast.score_sealed --mode synthetic   # FAKE data extended to Aug 2026, checks the code end to end

1. Each sealed file (v1, v2, v3) is checked against its fingerprint in SEALED_FORECASTS.md: if it was changed after
   sealing, the sheet says so and its scores do not count.
2. For every sealed window that has ended in the new data, the actual uplift of each barri is computed exactly as at
   forecast time (forecast.examples: same cutoff = the day after the old data end, same anchor rule, same visitors).
3. Scores per window: rank correlation of the forecast with what happened (rated barris = those ranked in the sealed
   file), top-10 precision against chance, the same for last year's pattern, and for v3 the Brier score of the
   hotspot chances.
Writes outputs/<mode>/sealed_scores/SCORE_SHEET.md and scores.csv: correlations and shares only (risk R10).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from shared import codes as C
from forecast import v1 as F
from shared import common as X
from shared import periods as PR
from shared import barris as sp
from shared import tourism as TM

ROOT = Path(__file__).resolve().parents[1]
FILES = {"v1": "forecast/live/live_forecasts.csv", "v2": "forecast_v2/live/live_forecasts_v2.csv",
         "v3": "forecast_v3/live/live_forecasts_v3.csv"}


def sealed_fingerprints() -> set:
    p = ROOT / "SEALED_FORECASTS.md"
    return set(re.findall(r"`([0-9a-f]{64})`", p.read_text(encoding="utf-8"))) if p.exists() else set()


def actuals(p: F.Panel, lf: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Actual uplift (log) and vs-average-day (log) per (target, barri), for windows inside the panel."""
    rows = []
    for (t, L), g in lf.groupby(["target", "lead"], sort=False):
        s, e = pd.Timestamp(g["start"].iloc[0]), pd.Timestamp(g["end"].iloc[0])
        if e > p.days[-1]:
            continue
        tg = pd.DataFrame([{"target": t, "key": g["key"].iloc[0], "kind": g["kind"].iloc[0], "year": s.year, "start": s, "end": e,
                            "scope": "city", "a_start": pd.NaT, "a_end": pd.NaT}])
        ex = F.examples(p, tg, int(L), cfg["anchor_days"], cfg["min_window_coverage"], fallback=True)
        if ex.empty:
            continue
        rows.append(pd.DataFrame({"target": t, "barri": ex["barri"], "y": ex["y"], "vs_avg": ex["y"] + ex["anchor_log"] - ex["year_log"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["target", "barri", "y", "vs_avg"])


def score_file(lf: pd.DataFrame, act: pd.DataFrame, k: int, hot_pct: float) -> pd.DataFrame:
    d = lf.merge(act, on=["target", "barri"], how="inner")
    d = d[d["rank"].notna() & d["y"].notna()]
    out = []
    for t, g in d.groupby("target", sort=False):
        if len(g) < 15:
            continue
        top = set(g.nlargest(k, "y")["barri"])
        col = "vs_average_pct" if "vs_average_pct" in g and "seasonal_naive_pct" not in g else "forecast_pct"
        target_col = "vs_avg" if col == "vs_average_pct" else "y"
        r = {"window": t, "kind": g["kind"].iloc[0], "lead": int(g["lead"].iloc[0]), "barris": len(g),
             "spearman": float(spearmanr(g[col], g[target_col])[0]),
             "top10": len(top & set(g.nlargest(k, col)["barri"])) / k, "chance": k / len(g)}
        if "seasonal_naive_pct" in g:
            r["spearman_last_year"] = float(spearmanr(g["seasonal_naive_pct"], g["y"])[0])
            r["top10_last_year"] = len(top & set(g.nlargest(k, "seasonal_naive_pct")["barri"])) / k
        if "p_hotspot" in g:
            o = (g["vs_avg"] >= np.log1p(hot_pct / 100)).astype(float)
            r["brier"] = float(((g["p_hotspot"] - o) ** 2).mean())
            r["base_rate"] = float(o.mean())
            r["brier_base_rate"] = float(((o.mean() - o) ** 2).mean())   # hindsight constant: a demanding reference
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "config" / "forecast_config.json").read_text(encoding="utf-8"))
    hot = json.loads((ROOT / "config" / "forecast_v3_config.json").read_text(encoding="utf-8"))["hotspot_pct"]
    pcfg = PR.load_config(ROOT / "config" / "periods_config.json")
    paths = dict(pcfg["paths"])
    pop = sp.load_population(paths["population"])
    cal = PR.load_calendar(pcfg["calendar"])
    out = ROOT / "outputs" / args.mode / "sealed_scores"
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "synthetic":
        from synthetic.daily_data import write_synthetic_daily
        paths.update(write_synthetic_daily(out / "_inputs", pop, cal, end="2026-08-31"))
    cmap = C.load_codemap(paths["codemap"])
    tb, tc = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    b, c = PR.daily_panel(PR.filter_visitors(tb, cfg["visitors_primary"]), PR.filter_visitors(tc, cfg["visitors_primary"]), pop)
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    p = F.make_panel(b, c, cat, pop)
    print(f"Scoring sealed forecasts · mode={args.mode} · data up to {p.days[-1]:%Y-%m-%d}", flush=True)
    if p.days[-1] <= pd.Timestamp("2025-08-31"):
        print("The data end on or before 31 Aug 2025: no sealed window can be scored yet. Use Smart Steps files that run later.")
    fps = sealed_fingerprints()
    L = [f"# Sealed forecasts, scored on new data ({args.mode})", ""]
    if args.mode == "synthetic":
        L += ["> **SYNTHETIC DATA. Nothing here is a finding.**", ""]
    L += [f"New data up to {p.days[-1]:%d %b %Y}. Each forecast was made from data up to 31 Aug 2025 and sealed before its window.", ""]
    allsc = []
    for model, rel in FILES.items():
        f = ROOT / "outputs" / args.mode / rel
        if not f.exists():
            L += [f"## {model}: no sealed file at `{rel}`", ""]
            continue
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        ok = digest in fps
        lf = pd.read_csv(f, dtype={"barri": str})
        act = actuals(p, lf, cfg)
        sc = score_file(lf, act, cfg["top_k"], hot)
        L += [f"## {model}: {'fingerprint matches the seal' if ok else '**fingerprint NOT in SEALED_FORECASTS.md: these scores do not count**'}", "",
              f"`{rel}` sha256 `{digest[:16]}…`. {len(sc)} of {lf['target'].nunique()} sealed windows have ended in the new data.", ""]
        if len(sc):
            sm = {"windows": len(sc), "mean rank correlation": round(sc["spearman"].mean(), 3),
                  "mean top-10 precision": round(sc["top10"].mean(), 2), "chance": round(sc["chance"].mean(), 2)}
            if "spearman_last_year" in sc:
                sm["last year: rank correlation"] = round(sc["spearman_last_year"].mean(), 3)
                sm["last year: top-10"] = round(sc["top10_last_year"].mean(), 2)
            if "brier" in sc:
                sm["Brier"] = round(sc["brier"].mean(), 4)
                sm["Brier of the hindsight base rate"] = round(sc["brier_base_rate"].mean(), 4)
            L += [X.md_table(pd.DataFrame([sm])), "", X.md_table(sc.round(3)), ""]
            allsc.append(sc.assign(model=model, fingerprint_ok=ok))
    if allsc:
        pd.concat(allsc).round(4).to_csv(out / "scores.csv", index=False)
    L += ["Correlations and shares only; no visitor counts (risk R10).", ""]
    (out / "SCORE_SHEET.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Read {out / 'SCORE_SHEET.md'}")


if __name__ == "__main__":
    main()
