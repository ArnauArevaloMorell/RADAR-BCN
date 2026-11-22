"""RADAR-BCN | WBS 1.4.7 | 2025 validation: does the index, built on 2023-2024 only, anticipate 2025 growth better
than the simple baseline?

Setup (Charter / Work Plan):
  training  : everything the index uses is dated <= Dec 2024 (indicator windows, saturated set)
  test      : Jan-Aug 2025 against the same months of 2024
  truth     : "real 2025 growth" = mean year-on-year log growth of visitor pressure over Jan-Aug 2025, relative to the
              city (same definition as indicator 1.4.2, applied to the test months)
  hit       : a barri is a HIT when its relative growth is in the top quartile of the universe (default rule).
              This threshold is a team decision, not in the Work Plan: results are always shown for three rules.
  metric    : precision@k = share of the top-k that are hits  (Critical criterion 5: index > baseline at k = 10)

Honest limits, printed with every result: 8 months, ~60 eligible barris, k = 10 -> each hit moves precision by 10
points, so a one- or two-hit difference between index and baseline is within noise.  `hypergeom_p` says how
unlikely the hits are for a RANDOM top-k; it does not test index vs baseline.  Weights are never tuned on the test.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

import eti as IX

HIT_RULES = ("top_quartile", "top_tercile", "above_city")


def hit_flags(growth_rel: pd.Series, rule: str = "top_quartile") -> pd.Series:
    """Boolean hit per barri from relative growth (NaN stays False)."""
    g = growth_rel.dropna()
    if rule == "top_quartile":
        thr = g.quantile(0.75)
    elif rule == "top_tercile":
        thr = g.quantile(2 / 3)
    elif rule == "above_city":
        thr = 0.0
    else:
        raise ValueError(f"rule must be one of {HIT_RULES}")
    return (growth_rel >= thr).fillna(False) if rule != "above_city" else (growth_rel > thr).fillna(False)


def precision_at_k(score: pd.Series, hits: pd.Series, k: int) -> dict:
    """Top-k by `score` (ties broken by index order) within the barris that have both a score and a truth."""
    d = pd.concat([score.rename("s"), hits.rename("h")], axis=1).dropna(subset=["s"])
    d = d[d["h"].notna()]
    n, pos = len(d), int(d["h"].sum())
    top = d.sort_values("s", ascending=False, kind="mergesort").head(k)
    h = int(top["h"].sum())
    return {"n": n, "k": k, "hits": h, "precision": h / k if k else np.nan,
            "chance_hits": round(k * pos / n, 2) if n else np.nan,
            "hypergeom_p": float(hypergeom.sf(h - 1, n, pos, k)) if n else np.nan,
            "top": list(top.index)}


def evaluate(comp: pd.DataFrame, truth: pd.DataFrame, k: int = 10, rule: str = "top_quartile",
             variants: Optional[dict] = None, ks=(5, 10, 15)) -> dict:
    """Run the full validation. `comp` = index.assemble output; `truth` = indicators.build_indicators on the TEST months."""
    variants = variants or IX.VARIANTS
    ranked = {name: IX.composite(comp, w, name="eti") for name, w in variants.items()}
    base = IX.baseline_scores(comp)
    g = truth["growth_rel_log"]
    # universe: barris the index is defined for AND whose 2025 growth could be measured
    main = ranked[next(iter(variants))]
    universe = main.index[main["eti_eligible"] & g.reindex(main.index).notna() & truth["eligible_visitors"].reindex(main.index).fillna(False)]
    hits = hit_flags(g.reindex(universe), rule)
    g_u = g.reindex(universe)

    rows = []
    for name, c in ranked.items():
        s = c["eti"].where(c["eti_eligible"]).reindex(universe)
        for kk in ks:
            r = precision_at_k(s, hits, kk)
            rows.append({"method": name, "k": kk, **{x: r[x] for x in ("hits", "precision", "chance_hits", "hypergeom_p")},
                         "spearman_vs_growth": float(spearmanr(s.dropna(), g_u.reindex(s.dropna().index))[0])})
    b = base.reindex(universe)
    for kk in ks:
        r = precision_at_k(b, hits, kk)
        rows.append({"method": "baseline (current pressure)", "k": kk,
                     **{x: r[x] for x in ("hits", "precision", "chance_hits", "hypergeom_p")},
                     "spearman_vs_growth": float(spearmanr(b.dropna(), g_u.reindex(b.dropna().index))[0])})
    table = pd.DataFrame(rows)

    # Charter objectives that the validation can check
    eti = main
    top_idx = precision_at_k(eti["eti"].where(eti["eti_eligible"]).reindex(universe), hits, k)
    top_base = precision_at_k(b, hits, k)
    emerging = eti["eti"].where(eti["eti_eligible"] & ~eti["is_saturated"]).reindex(universe)
    em = precision_at_k(emerging, hits, k)
    pressure_top10 = set(base.dropna().nlargest(10).index)                      # 10 highest visitor pressure (2024)
    flagged_hits = [c for c in em["top"] if bool(hits.get(c, False))]
    obj = {
        "k": k, "hit_rule": rule, "universe_size": len(universe), "hits_in_universe": int(hits.sum()),
        "objective_5_index_precision": top_idx["precision"], "objective_5_baseline_precision": top_base["precision"],
        "objective_5_met": bool(top_idx["precision"] > top_base["precision"]),
        "objective_4_coverage": IX.coverage(eti),
        "emerging_top": em["top"], "emerging_hits": flagged_hits,
        "objective_2_hits_not_in_top10_pressure": [c for c in flagged_hits if c not in pressure_top10],
        "objective_1_flagged_outside_ciutat_vella": [c for c in em["top"] if c not in IX.CIUTAT_VELLA],
        "index_top": top_idx["top"], "baseline_top": top_base["top"],
    }
    return {"table": table, "objectives": obj, "universe": list(universe), "hits": hits}


def rule_sensitivity(comp: pd.DataFrame, truth: pd.DataFrame, k: int = 10, weights: Optional[dict] = None) -> pd.DataFrame:
    """Index vs baseline precision@k under each hit rule (shows how much the verdict depends on the threshold)."""
    rows = []
    for rule in HIT_RULES:
        t = evaluate(comp, truth, k=k, rule=rule, variants={"ETI (equal weights)": weights or IX.DEFAULT_WEIGHTS},
                     ks=(k,))["table"]
        e = t[t["method"] == "ETI (equal weights)"].iloc[0]
        b = t[t["method"].str.startswith("baseline")].iloc[0]
        rows.append({"hit_rule": rule, "index_hits": e["hits"], "baseline_hits": b["hits"],
                     "chance_hits": e["chance_hits"], "index_beats_baseline": bool(e["hits"] > b["hits"])})
    return pd.DataFrame(rows)
