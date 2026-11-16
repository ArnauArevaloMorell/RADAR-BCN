"""Evaluate the fixed 2023-24 recipes separately on Jan-Apr and May-Aug 2025.

Index features and the saturated set are frozen at Dec 2024, matching the existing
Jan-Aug 2025 validation. Each outcome window is compared with the same months of 2024.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

# Use small in-memory SciPy fallbacks if this runtime does not include SciPy.
try:
    import scipy.stats  # noqa: F401
except ModuleNotFoundError:
    scipy = types.ModuleType("scipy")
    stats = types.ModuleType("scipy.stats")

    def spearmanr(a, b=None):
        x = pd.Series(a)
        y = pd.Series(b) if b is not None else x
        d = pd.concat([x.reset_index(drop=True), y.reset_index(drop=True)], axis=1).dropna()
        rho = d.iloc[:, 0].rank(method="average").corr(d.iloc[:, 1].rank(method="average")) if len(d) > 1 else np.nan
        return rho, np.nan

    class Hypergeom:
        @staticmethod
        def sf(x, M, n, N):
            lo, hi = max(int(x) + 1, 0), min(int(n), int(N))
            if M < 0 or n > M or N > M:
                return np.nan
            den = math.comb(int(M), int(N))
            return sum(math.comb(int(n), k) * math.comb(int(M - n), int(N - k)) / den
                       for k in range(lo, hi + 1)
                       if 0 <= k <= n and 0 <= N - k <= M - n)

    stats.spearmanr = spearmanr
    stats.hypergeom = Hypergeom
    scipy.stats = stats
    sys.modules["scipy"] = scipy
    sys.modules["scipy.stats"] = stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codes as C  # noqa: E402
import eti as E  # noqa: E402
import indicators as I  # noqa: E402
import pipeline as P  # noqa: E402
import spillover as SP  # noqa: E402
import tourism as TM  # noqa: E402
import telefonica_io as TIO  # noqa: E402
import validation as V  # noqa: E402

OUT = ROOT / "outputs" / "real"
POP_PATH = ROOT / "data" / "public" / "Padro_population_by_neighbourhood_2023_2025.csv"
MOB_PATH = ROOT / "data" / "telefonica" / "mobility_monthly_od.csv"
TOURISM_ZIP = ROOT / "data" / "telefonica" / "output_limite_legal_turismo_v2.zip"
CODEMAP_PATH = ROOT / "data" / "telefonica" / "mobility_monthly_od_codemap.csv"
REF = ("2023-01-01", "2024-12-01")
TRAIN = ("2024-01-01", "2024-12-01")
TRAIN_M = pd.date_range(*TRAIN, freq="MS")
TESTS = {
    "Jan-Apr 2025": ("2025-01-01", "2025-04-01"),
    "May-Aug 2025": ("2025-05-01", "2025-08-01"),
}
WEIGHTS = {
    "equal4 (original)": {"pressure": 1, "growth": 1, "mix": 1, "spill": 1},
    "no-pressure equal G/M/S": {"pressure": 0, "growth": 1, "mix": 1, "spill": 1},
    "no-pressure 50/25/25": {"pressure": 0, "growth": 0.50, "mix": 0.25, "spill": 0.25},
    "growth-only": {"pressure": 0, "growth": 1, "mix": 0, "spill": 0},
}
K = 10


def intl_growth_mix(vp, city, months, eligible):
    """YoY log growth in international visitors per resident, relative to city."""
    cols = ["month", "barrio", "intl", "population", "completeness"]
    b = vp[cols].copy()
    bp = b[cols].rename(columns={"intl": "intl_prev", "population": "population_prev",
                                 "completeness": "completeness_prev"})
    bp["month"] += pd.DateOffset(years=1)
    d = b.merge(bp, on=["month", "barrio"], how="left")

    c = city[["month", "intl", "population", "completeness"]].copy()
    cp = c.rename(columns={"intl": "intl_prev", "population": "population_prev",
                           "completeness": "completeness_prev"})
    cp["month"] += pd.DateOffset(years=1)
    c = c.merge(cp, on="month", how="left").set_index("month")
    city_ok = ((c["completeness"] >= I.MIN_COMPLETENESS)
               & (c["completeness_prev"] >= I.MIN_COMPLETENESS)
               & (c["intl"] > 0) & (c["intl_prev"] > 0)
               & (c["population"] > 0) & (c["population_prev"] > 0))
    c["city_intl_growth"] = np.where(
        city_ok, np.log((c["intl"] / c["population"]) / (c["intl_prev"] / c["population_prev"])), np.nan)

    d = d[d["month"].isin(months)].copy()
    barrio_ok = ((d["completeness"] >= I.MIN_COMPLETENESS)
                 & (d["completeness_prev"] >= I.MIN_COMPLETENESS)
                 & (d["intl"] > 0) & (d["intl_prev"] > 0)
                 & (d["population"] > 0) & (d["population_prev"] > 0))
    d["intl_growth_rel"] = np.where(
        barrio_ok,
        np.log((d["intl"] / d["population"]) / (d["intl_prev"] / d["population_prev"]))
        - d["month"].map(c["city_intl_growth"]), np.nan)
    g = d.groupby("barrio")["intl_growth_rel"].agg(["mean", "count"])
    reference = eligible.reindex(g.index, fill_value=False) & (g["count"] >= 4)
    z = I.robust_z(g["mean"], ref=reference).where(g["count"] >= 4)
    z.name = "mix_intl_growth_z"
    return z


def alt_spill(comp, flows, pop, saturated, months):
    """YoY percent growth in saturated-origin trips per 1,000 destination residents."""
    t = SP.add_yoy(SP.spillover_table(flows, pop, saturated))
    w = t[t["month"].isin(months)]
    g = w.groupby("dest").agg(
        per1k_growth=("per1k_yoy_pct", "median"), n_months=("per1k_yoy_pct", "count"),
        censoring=("censoring_rate", "mean"), is_saturated=("is_saturated", "max"),
        low_pop=("low_pop", "max"))
    ref = (~g["is_saturated"].astype(bool) & ~g["low_pop"].astype(bool)
           & (g["censoring"] <= 0.5) & (g["n_months"] >= 4))
    z = I.robust_z(g["per1k_growth"], ref=ref)
    measurable = (g["censoring"] <= 0.5) & (g["n_months"] >= 4)
    out = comp.copy()
    out["spillover_z"] = z.reindex(out.index).where(measurable.reindex(out.index, fill_value=False))
    return out


def score_metrics(scores, target, target_eligible, universe, baseline, target_name,
                  scope, candidate, weight_name, mix_name, spill_name):
    universe = pd.Index(universe).intersection(target_eligible[target_eligible].index)
    hits = V.hit_flags(target.reindex(universe), "top_quartile")
    scores = scores.reindex(universe).dropna()
    top = scores.sort_values(ascending=False, kind="mergesort").head(K).index
    baseline_scores = baseline.reindex(universe).dropna()
    baseline_top = baseline_scores.sort_values(ascending=False, kind="mergesort").head(K).index
    positive_n = int(hits.reindex(scores.index).fillna(False).sum())
    baseline_positive_n = int(hits.reindex(baseline_scores.index).fillna(False).sum())
    rho, _ = V.spearmanr(scores, target.reindex(scores.index))
    hits_n = int(hits.reindex(top).fillna(False).sum())
    baseline_hits = int(hits.reindex(baseline_top).fillna(False).sum())
    return {
        "period": target_name, "scope": scope, "target": "total visitor pressure" if scope != "international only; intl target" else "international visitor pressure",
        "candidate": candidate, "weights": weight_name, "mix": mix_name, "spillover": spill_name,
        "universe_n": len(universe), "ranked_n": len(scores), "hits_top10": hits_n,
        "precision_at_10": hits_n / K,
        "chance_hits": K * positive_n / len(scores) if len(scores) else np.nan,
        "baseline_hits": baseline_hits, "delta_vs_baseline": hits_n - baseline_hits,
        "spearman_vs_growth": float(rho),
    }


def main():
    pop = SP.load_population(POP_PATH)
    cmap = C.load_codemap(CODEMAP_PATH)
    tv_b = TM.load_barrio_month(TOURISM_ZIP, cmap)
    tv_c = TM.load_city_month(TOURISM_ZIP)
    mobility_segments = pd.read_csv(MOB_PATH, dtype={"origin": str, "dest": str, "segment": str},
                                    parse_dates=["month"])
    flows_all = TIO.load_monthly_aggregate(MOB_PATH)
    flows_intl = (mobility_segments[mobility_segments["segment"].eq("Internacional")]
                  .groupby(["month", "origin", "dest"], as_index=False)["viajes"].sum()
                  .rename(columns={"viajes": "trips"}))
    flows_intl = flows_intl[flows_intl["origin"].ne(flows_intl["dest"])].reset_index(drop=True)

    all_runs = {}
    for period, test in TESTS.items():
        all_runs[period] = P.run(pop, tv_b, tv_c, flows_all, ref=REF, train=TRAIN, test=test,
                                 k_saturated=10, k=K, rule="top_quartile")
    base = all_runs["Jan-Apr 2025"]
    comp_all = base["components"].copy()
    baseline_all = E.baseline_scores(comp_all)
    months_24 = pd.date_range(*TRAIN, freq="MS")
    vp_24 = base["visitor_pressure"][base["visitor_pressure"]["month"] <= pd.Timestamp("2024-12-01")]
    city_24 = base["city_pressure"][base["city_pressure"]["month"] <= pd.Timestamp("2024-12-01")]
    flow_24 = flows_all[flows_all["month"] <= pd.Timestamp("2024-12-01")]

    comp_mix_intl = comp_all.copy()
    comp_mix_intl["mix_z"] = intl_growth_mix(vp_24, city_24, months_24,
                                               comp_all["eligible_visitors"]).reindex(comp_all.index)
    comp_spill_alt = alt_spill(comp_all, flow_24, pop, base["saturated"], months_24)
    comp_both_alt = alt_spill(comp_mix_intl, flow_24, pop, base["saturated"], months_24)

    rows = []
    for period, r in all_runs.items():
        universe = pd.Index(r["result"]["universe"])
        target = r["truth"]["growth_rel_log"]
        eligible = r["truth"]["eligible_visitors"]
        for mix_label, comp_m in [("original mix", comp_all),
                                  ("intl-per-capita growth as mix", comp_mix_intl)]:
            for spill_label, comp_ms in [("original spillover", comp_m),
                                         ("spill-per-capita growth", comp_both_alt if mix_label != "original mix" else comp_spill_alt)]:
                for weight_label, weights in WEIGHTS.items():
                    ranked = E.composite(comp_ms, weights, name="eti")
                    scores = ranked["eti"].where(ranked["eti_eligible"])
                    candidate = f"{weight_label} | {mix_label} | {spill_label}"
                    rows.append(score_metrics(scores, target, eligible, universe, baseline_all, period,
                                              "all visitors", candidate, weight_label, mix_label, spill_label))

        # Baseline is repeated per period because the observed target window changes.
        rows.append(score_metrics(baseline_all, target, eligible, universe, baseline_all, period,
                                  "baseline", "current total pressure", "baseline", "n/a", "n/a"))

    # International-only calculations. Within international visitors, mix means tourist vs day-tripper.
    old_expected = TM.EXPECTED_SEGMENTS
    try:
        TM.EXPECTED_SEGMENTS = 2
        tv_b_i = tv_b[tv_b["origen"].eq("Internacional")].copy()
        tv_c_i = tv_c[tv_c["origen"].eq("Internacional")].copy()
        runs_i = {period: P.run(pop, tv_b_i, tv_c_i, flows_intl, ref=REF, train=TRAIN, test=test,
                                k_saturated=10, k=K, rule="top_quartile")
                  for period, test in TESTS.items()}
    finally:
        TM.EXPECTED_SEGMENTS = old_expected
    base_i = runs_i["Jan-Apr 2025"]
    comp_i = base_i["components"].copy()
    comp_i["mix_z"] = comp_i["mix_tourist_z"]
    baseline_i = E.baseline_scores(comp_i)
    flow_i_24 = flows_intl[flows_intl["month"] <= pd.Timestamp("2024-12-01")]
    comp_i_alt = alt_spill(comp_i, flow_i_24, pop, base_i["saturated"], months_24)

    for period, r_i in runs_i.items():
        # Compare international-only scores with both total-tourism and international targets.
        r_all = all_runs[period]
        comp_for_period = comp_i.copy()
        universe_all = pd.Index(r_all["result"]["universe"])
        truth_all = r_all["truth"]
        for spill_label, comp_scope in [("original spillover", comp_i),
                                        ("spill-per-capita growth", comp_i_alt)]:
            for weight_label, weights in WEIGHTS.items():
                ranked = E.composite(comp_scope, weights, name="eti")
                scores = ranked["eti"].where(ranked["eti_eligible"])
                candidate = f"{weight_label} | international-only | international tourist/day-trip mix | {spill_label}"
                rows.append(score_metrics(scores, truth_all["growth_rel_log"], truth_all["eligible_visitors"],
                                          universe_all, baseline_all, period, "international only vs total",
                                          candidate, weight_label, "international tourist/day-trip mix", spill_label))

                truth_i = r_i["truth"]
                universe_i = pd.Index(r_i["result"]["universe"])
                rows.append(score_metrics(scores, truth_i["growth_rel_log"], truth_i["eligible_visitors"],
                                          universe_i, baseline_i, period, "international only; intl target",
                                          candidate, weight_label, "international tourist/day-trip mix", spill_label))

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "proposal_experiments_2025_subperiods.csv", index=False)
    summary = (result.groupby(["period", "scope", "target", "candidate"], as_index=False)
               .agg(ranked_n=("ranked_n", "first"), hits_top10=("hits_top10", "first"),
                    baseline_hits=("baseline_hits", "first"), chance_hits=("chance_hits", "first"),
                    delta_vs_baseline=("delta_vs_baseline", "first"),
                    spearman_vs_growth=("spearman_vs_growth", "first")))
    summary.to_csv(OUT / "proposal_experiments_2025_subperiods_summary.csv", index=False)
    print("FEATURES frozen: Jan-Dec 2024; REF for saturated set: Jan 2023-Dec 2024")
    print("OUTCOMES: Jan-Apr 2025 vs Jan-Apr 2024; May-Aug 2025 vs May-Aug 2024")
    print("TOP ALL-VISITOR VARIANTS BY HITS, SEPARATELY BY PERIOD")
    print(summary[(summary["scope"] == "all visitors")
                  & (summary["target"] == "total visitor pressure")]
          .sort_values(["period", "hits_top10", "spearman_vs_growth"], ascending=[True, False, False])
          .groupby("period", sort=False).head(8).to_string(index=False))
    print("\nBASELINE BY PERIOD")
    print(summary[summary["scope"] == "baseline"].to_string(index=False))
    print("\nINTERNATIONAL-ONLY, TOTAL-VISITOR TARGET, TOP BY HITS")
    print(summary[(summary["scope"] == "international only vs total")]
          .sort_values(["period", "hits_top10", "spearman_vs_growth"], ascending=[True, False, False])
          .groupby("period", sort=False).head(5).to_string(index=False))
    print("\nOUTPUTS")
    print(OUT / "proposal_experiments_2025_subperiods.csv")
    print(OUT / "proposal_experiments_2025_subperiods_summary.csv")


if __name__ == "__main__":
    main()
