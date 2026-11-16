"""Fit interpretable index weights on the 2024 historical check and evaluate on 2025.

Training protocol
-----------------
Features: Jan-Jun 2024 indicators, calculated relative to the same months in 2023.
Label:    whether a barrio's Jul-Dec 2024 relative visitor-pressure growth is in
          the top quartile.
Test:     Jan-Aug 2025 relative visitor-pressure growth, using index features
          calculated on Jan-Dec 2024.

The optimizer is in weight_learning.py. No 2025 value is used to fit coefficients.
The fitted model is a regularised logistic regression with non-negative component
weights summing to one. Output files are written to outputs/real/.
"""
from __future__ import annotations

import math
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd


def _install_scipy_fallback() -> None:
    """Supply tiny scipy.stats fallbacks only when SciPy is absent from this runtime."""
    try:
        import scipy.stats  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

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


_install_scipy_fallback()
sys.path.insert(0, str(Path(__file__).resolve().parent))

import codes as C  # noqa: E402
import eti as E  # noqa: E402
import indicators as I  # noqa: E402
import pipeline as P  # noqa: E402
import spillover as SP  # noqa: E402
import tourism as TM  # noqa: E402
import telefonica_io as TIO  # noqa: E402
import validation as V  # noqa: E402
from weight_learning import DEFAULT_ALPHA, fit_simplex_logistic, predict_probability  # noqa: E402


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "real"
OUTPUT.mkdir(parents=True, exist_ok=True)
END_TRAIN = pd.Timestamp("2024-12-01")
TRAIN_FEATURE_MONTHS = pd.date_range("2024-01-01", "2024-06-01", freq="MS")
TRAIN_TARGET_MONTHS = pd.date_range("2024-07-01", "2024-12-01", freq="MS")
TEST_FEATURE_MONTHS = pd.date_range("2024-01-01", "2024-12-01", freq="MS")
TEST_TARGET_MONTHS = pd.date_range("2025-01-01", "2025-08-01", freq="MS")
HIT_RULE = "top_quartile"
K = 10


def _load_real_data():
    pop = SP.load_population(ROOT / "data" / "public" / "Padro_population_by_neighbourhood_2023_2025.csv")
    cmap = C.load_codemap(ROOT / "data" / "telefonica" / "mobility_monthly_od_codemap.csv")
    tourism_zip = ROOT / "data" / "telefonica" / "output_limite_legal_turismo_v2.zip"
    tv_barrio = TM.load_barrio_month(tourism_zip, cmap)
    tv_city = TM.load_city_month(tourism_zip)
    mobility_path = ROOT / "data" / "telefonica" / "mobility_monthly_od.csv"
    by_segment = pd.read_csv(mobility_path, dtype={"origin": str, "dest": str, "segment": str},
                             parse_dates=["month"])
    flows_all = TIO.load_monthly_aggregate(mobility_path)
    flows_intl = (by_segment[by_segment["segment"].eq("Internacional")]
                  .groupby(["month", "origin", "dest"], as_index=False)["viajes"].sum()
                  .rename(columns={"viajes": "trips"}))
    flows_intl = flows_intl[flows_intl["origin"].ne(flows_intl["dest"])].reset_index(drop=True)
    return pop, tv_barrio, tv_city, flows_all, flows_intl


def _fit_window(pop, tv_barrio, tv_city, flows, train, test, ref):
    return P.run(pop, tv_barrio, tv_city, flows, ref=ref, train=train, test=test,
                 k_saturated=10, k=K, rule=HIT_RULE)


def _international_growth_mix(vp, city, months, eligible):
    """YoY log growth in international visitors per resident, relative to the city."""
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
    c["intl_growth_city"] = np.where(
        city_ok, np.log((c["intl"] / c["population"]) / (c["intl_prev"] / c["population_prev"])), np.nan)

    d = d[d["month"].isin(months)].copy()
    barrio_ok = ((d["completeness"] >= I.MIN_COMPLETENESS)
                 & (d["completeness_prev"] >= I.MIN_COMPLETENESS)
                 & (d["intl"] > 0) & (d["intl_prev"] > 0)
                 & (d["population"] > 0) & (d["population_prev"] > 0))
    d["intl_growth_rel"] = np.where(
        barrio_ok,
        np.log((d["intl"] / d["population"]) / (d["intl_prev"] / d["population_prev"]))
        - d["month"].map(c["intl_growth_city"]), np.nan)
    g = d.groupby("barrio")["intl_growth_rel"].agg(["mean", "count"])
    reference = eligible.reindex(g.index, fill_value=False) & (g["count"] >= 4)
    z = I.robust_z(g["mean"], ref=reference).where(g["count"] >= 4)
    z.name = "mix_intl_growth_z"
    return z


def _spill_per_capita_growth(comp, flows, pop, saturated, months):
    """YoY percent growth in saturated-origin trips per 1,000 destination residents."""
    t = SP.add_yoy(SP.spillover_table(flows, pop, saturated))
    w = t[t["month"].isin(pd.DatetimeIndex(months))]
    g = w.groupby("dest").agg(
        per1k_growth=("per1k_yoy_pct", "median"),
        n_months=("per1k_yoy_pct", "count"),
        censoring=("censoring_rate", "mean"),
        is_saturated=("is_saturated", "max"),
        low_pop=("low_pop", "max"),
    )
    reference = (~g["is_saturated"].astype(bool) & ~g["low_pop"].astype(bool)
                 & (g["censoring"] <= 0.5) & (g["n_months"] >= 4))
    z = I.robust_z(g["per1k_growth"], ref=reference)
    measurable = (g["censoring"] <= 0.5) & (g["n_months"] >= 4)
    out = comp.copy()
    out["spill_percap_growth_z"] = z.reindex(out.index).where(measurable.reindex(out.index, fill_value=False))
    return out


def _feature_frame(comp, spec):
    """Create named model inputs from a component table and feature specification."""
    frame = pd.DataFrame(index=comp.index)
    for name, column in spec:
        frame[name] = comp[column]
    return frame


def _eligible_rows(comp, frame, universe):
    common = pd.Index(universe)
    count = frame.reindex(common).notna().sum(axis=1)
    minimum = min(3, frame.shape[1])
    visitor_ok = comp["eligible_visitors"].reindex(common).fillna(False).astype(bool)
    return common[visitor_ok & (count >= minimum)]


def _ranking_metrics(scores, target, labels, universe, baseline_scores):
    scores = scores.reindex(universe).dropna()
    labels = labels.reindex(universe)
    target = target.reindex(universe)
    result = V.precision_at_k(scores, labels, K)
    baseline = V.precision_at_k(baseline_scores.reindex(universe), labels, K)
    rho, _ = V.spearmanr(scores, target.reindex(scores.index))
    return {
        "universe_n": len(universe),
        "ranked_n": int(scores.notna().sum()),
        "hits_top10": int(result["hits"]),
        "precision_at_10": float(result["precision"]),
        "chance_hits": float(result["chance_hits"]),
        "hypergeom_p_vs_random": float(result["hypergeom_p"]),
        "baseline_hits": int(baseline["hits"]),
        "baseline_chance_hits": float(baseline["chance_hits"]),
        "delta_vs_baseline": int(result["hits"] - baseline["hits"]),
        "spearman_vs_growth": float(rho),
    }


def _training_labels(result):
    universe = pd.Index(result["result"]["universe"])
    growth = result["truth"]["growth_rel_log"].reindex(universe)
    labels = V.hit_flags(growth, HIT_RULE).astype(int)
    return universe, growth, labels


def main():
    pop, tv_b_all, tv_c_all, flows_all, flows_intl = _load_real_data()
    cutoff = pd.Timestamp("2024-12-01")
    tv_b_24 = tv_b_all[tv_b_all["month"] <= cutoff].copy()
    tv_c_24 = tv_c_all[tv_c_all["month"] <= cutoff].copy()
    flows_all_24 = flows_all[flows_all["month"] <= cutoff].copy()
    flows_intl_24 = flows_intl[flows_intl["month"] <= cutoff].copy()

    # Historical supervised training data: no rows after 2024 are passed into the fit check.
    train_all = P.run_weight_check(pop, tv_b_24, tv_c_24, flows_all_24, k=K, rule=HIT_RULE)
    train_universe, train_growth, train_labels = _training_labels(train_all)

    # The official 2025 setup: all index features and the saturated set use data through Dec 2024.
    test_all = _fit_window(pop, tv_b_all, tv_c_all, flows_all,
                           train=("2024-01-01", "2024-12-01"),
                           test=("2025-01-01", "2025-08-01"),
                           ref=("2023-01-01", "2024-12-01"))
    test_universe = pd.Index(test_all["result"]["universe"])
    test_growth = test_all["truth"]["growth_rel_log"]
    test_labels = V.hit_flags(test_growth.reindex(test_universe), HIT_RULE)
    baseline = E.baseline_scores(test_all["components"])

    # Alternative all-visitor features are calculated strictly through each feature cutoff.
    train_vp = train_all["visitor_pressure"][train_all["visitor_pressure"]["month"] <= TRAIN_FEATURE_MONTHS.max()]
    train_city = train_all["city_pressure"][train_all["city_pressure"]["month"] <= TRAIN_FEATURE_MONTHS.max()]
    train_spill_flows = flows_all_24[flows_all_24["month"] <= TRAIN_FEATURE_MONTHS.max()]
    train_mix = _international_growth_mix(train_vp, train_city, TRAIN_FEATURE_MONTHS,
                                          train_all["components"]["eligible_visitors"])
    train_alt_mix = train_all["components"].copy()
    train_alt_mix["mix_intl_growth_z"] = train_mix.reindex(train_alt_mix.index)
    train_alt_spill = _spill_per_capita_growth(
        train_all["components"], train_spill_flows, pop, train_all["saturated"], TRAIN_FEATURE_MONTHS)
    train_both_alt = train_alt_mix.copy()
    train_both_alt["spill_percap_growth_z"] = train_alt_spill["spill_percap_growth_z"]

    test_vp = test_all["visitor_pressure"][test_all["visitor_pressure"]["month"] <= cutoff]
    test_city = test_all["city_pressure"][test_all["city_pressure"]["month"] <= cutoff]
    test_spill_flows = flows_all[flows_all["month"] <= cutoff]
    test_mix = _international_growth_mix(test_vp, test_city, TEST_FEATURE_MONTHS,
                                         test_all["components"]["eligible_visitors"])
    test_alt_mix = test_all["components"].copy()
    test_alt_mix["mix_intl_growth_z"] = test_mix.reindex(test_alt_mix.index)
    test_alt_spill = _spill_per_capita_growth(
        test_all["components"], test_spill_flows, pop, test_all["saturated"], TEST_FEATURE_MONTHS)
    test_both_alt = test_alt_mix.copy()
    test_both_alt["spill_percap_growth_z"] = test_alt_spill["spill_percap_growth_z"]

    # International-only data stream. Set the expected segment count to the two
    # international visit types while calculating these indicators, then restore it.
    tv_b_i = tv_b_all[tv_b_all["origen"].eq("Internacional")].copy()
    tv_c_i = tv_c_all[tv_c_all["origen"].eq("Internacional")].copy()
    tv_b_i24 = tv_b_24[tv_b_24["origen"].eq("Internacional")].copy()
    tv_c_i24 = tv_c_24[tv_c_24["origen"].eq("Internacional")].copy()
    old_expected_segments = TM.EXPECTED_SEGMENTS
    TM.EXPECTED_SEGMENTS = 2
    try:
        train_i = P.run_weight_check(pop, tv_b_i24, tv_c_i24, flows_intl_24, k=K, rule=HIT_RULE)
        test_i = _fit_window(pop, tv_b_i, tv_c_i, flows_intl,
                             train=("2024-01-01", "2024-12-01"),
                             test=("2025-01-01", "2025-08-01"),
                             ref=("2023-01-01", "2024-12-01"))
    finally:
        TM.EXPECTED_SEGMENTS = old_expected_segments

    train_i_comp = train_i["components"].copy()
    train_i_comp["mix_intl_type_z"] = train_i_comp["mix_tourist_z"]
    train_i_spill_flows = flows_intl_24[flows_intl_24["month"] <= TRAIN_FEATURE_MONTHS.max()]
    train_i_comp = _spill_per_capita_growth(
        train_i_comp, train_i_spill_flows, pop, train_i["saturated"], TRAIN_FEATURE_MONTHS)

    test_i_comp = test_i["components"].copy()
    test_i_comp["mix_intl_type_z"] = test_i_comp["mix_tourist_z"]
    test_i_spill_flows = flows_intl[flows_intl["month"] <= cutoff]
    test_i_comp = _spill_per_capita_growth(
        test_i_comp, test_i_spill_flows, pop, test_i["saturated"], TEST_FEATURE_MONTHS)

    specs = [
        ("all_full", train_all["components"], test_all["components"],
         [("pressure", "pressure_z"), ("growth", "growth_z"), ("mix", "mix_z"), ("spill", "spillover_z")]),
        ("all_no_pressure", train_all["components"], test_all["components"],
         [("growth", "growth_z"), ("mix", "mix_z"), ("spill", "spillover_z")]),
        ("all_no_pressure_intl_growth_mix", train_alt_mix, test_alt_mix,
         [("growth", "growth_z"), ("mix_intl_growth", "mix_intl_growth_z"),
          ("spill", "spillover_z")]),
        ("all_no_pressure_alt_spill", train_alt_spill, test_alt_spill,
         [("growth", "growth_z"), ("mix", "mix_z"),
          ("spill_percap_growth", "spill_percap_growth_z")]),
        ("all_intl_growth_mix", train_alt_mix, test_alt_mix,
         [("pressure", "pressure_z"), ("growth", "growth_z"),
          ("mix_intl_growth", "mix_intl_growth_z"), ("spill", "spillover_z")]),
        ("all_alt_spill", train_alt_spill, test_alt_spill,
         [("pressure", "pressure_z"), ("growth", "growth_z"), ("mix", "mix_z"),
          ("spill_percap_growth", "spill_percap_growth_z")]),
        ("all_both_alternatives", train_both_alt, test_both_alt,
         [("pressure", "pressure_z"), ("growth", "growth_z"),
          ("mix_intl_growth", "mix_intl_growth_z"), ("spill_percap_growth", "spill_percap_growth_z")]),
        ("all_no_pressure_both_alternatives", train_both_alt, test_both_alt,
         [("growth", "growth_z"), ("mix_intl_growth", "mix_intl_growth_z"),
          ("spill_percap_growth", "spill_percap_growth_z")]),
        ("all_growth_only", train_all["components"], test_all["components"], [("growth", "growth_z")]),
        ("all_mix_only", train_all["components"], test_all["components"], [("mix", "mix_z")]),
        ("all_spill_only", train_all["components"], test_all["components"], [("spill", "spillover_z")]),
        ("international_only_full", train_i_comp, test_i_comp,
         [("pressure_intl", "pressure_z"), ("growth_intl", "growth_z"),
          ("mix_intl_type", "mix_intl_type_z"), ("spill_intl", "spillover_z")]),
        ("international_only_no_pressure", train_i_comp, test_i_comp,
         [("growth_intl", "growth_z"), ("mix_intl_type", "mix_intl_type_z"),
          ("spill_intl", "spillover_z")]),
        ("international_only_growth", train_i_comp, test_i_comp, [("growth_intl", "growth_z")]),
        ("international_only_mix", train_i_comp, test_i_comp, [("mix_intl_type", "mix_intl_type_z")]),
        ("international_only_spill", train_i_comp, test_i_comp, [("spill_intl", "spillover_z")]),
    ]

    trained = {}
    model_rows = []
    weight_rows = []
    prediction_rows = []
    for method, train_comp, test_comp, spec in specs:
        xtr_all = _feature_frame(train_comp, spec)
        xte_all = _feature_frame(test_comp, spec)
        train_universe_i = train_universe.intersection(xtr_all.index)
        train_rows = _eligible_rows(train_comp, xtr_all, train_universe_i)
        xtr = xtr_all.reindex(train_rows).fillna(0.0)
        ytr = train_labels.reindex(train_rows)
        model = fit_simplex_logistic(xtr, ytr, alpha=DEFAULT_ALPHA)
        if not np.isclose(sum(model["weights"].values()), 1.0, atol=1e-8):
            raise RuntimeError(f"{method}: learned weights do not sum to one")
        if min(model["weights"].values()) < -1e-10:
            raise RuntimeError(f"{method}: learned a negative weight")
        trained[method] = model

        test_rows = _eligible_rows(test_comp, xte_all, test_universe)
        xte = xte_all.reindex(test_rows).fillna(0.0)
        probability = predict_probability(model, xte)
        metric = _ranking_metrics(probability, test_growth, test_labels, test_universe, baseline)
        model_rows.append({
            "model_type": "learned_logistic",
            "method": method,
            "alpha": model["alpha"],
            "training_rows": model["training_rows"],
            "training_positive_labels": model["training_positives"],
            "training_prevalence": model["training_prevalence"],
            "training_log_loss": model["training_log_loss"],
            "iterations": model["iterations"],
            "converged": model["converged"],
            **metric,
        })
        for component, weight in model["weights"].items():
            weight_rows.append({"method": method, "component": component, "learned_weight": weight,
                                "alpha": model["alpha"], "training_rows": model["training_rows"],
                                "training_positive_labels": model["training_positives"],
                                "training_log_loss": model["training_log_loss"]})
        names = (pop[["neighbourhood_code", "neighbourhood_name"]]
                 .drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"])
        ordered = probability.sort_values(ascending=False, kind="mergesort").head(K)
        for rank, (code, prob) in enumerate(ordered.items(), start=1):
            prediction_rows.append({"method": method, "rank": rank, "neighbourhood_code": code,
                                    "neighbourhood_name": names.get(code),
                                    "predicted_probability": float(prob),
                                    "actual_2025_top_quartile_hit": bool(test_labels.get(code, False))})

    # Fixed index recipes provide a direct comparison with the hand-set formulas used so far.
    fixed_specs = [
        ("fixed_equal4", test_all["components"], {"pressure": 1, "growth": 1, "mix": 1, "spill": 1}),
        ("fixed_no_pressure_equal", test_all["components"], {"pressure": 0, "growth": 1, "mix": 1, "spill": 1}),
        ("fixed_no_pressure_50_25_25", test_all["components"],
         {"pressure": 0, "growth": 0.50, "mix": 0.25, "spill": 0.25}),
        ("fixed_growth_only", test_all["components"], {"pressure": 0, "growth": 1, "mix": 0, "spill": 0}),
    ]
    fixed_rows = []
    for name, comp, weights in fixed_specs:
        ranked = E.composite(comp, weights, name="ml_fixed")
        score = ranked["ml_fixed"].where(ranked["ml_fixed_eligible"])
        fixed_rows.append({"model_type": "fixed_reference", "method": name,
                           "training_rows": np.nan, "training_positive_labels": np.nan,
                           "training_prevalence": np.nan, "training_log_loss": np.nan,
                           "alpha": np.nan, "iterations": np.nan, "converged": np.nan,
                           **_ranking_metrics(score, test_growth, test_labels, test_universe, baseline)})

    baseline_metric = _ranking_metrics(baseline, test_growth, test_labels, test_universe, baseline)
    model_rows.append({"model_type": "baseline", "method": "current_total_pressure", **baseline_metric})
    metrics_df = pd.DataFrame(model_rows + fixed_rows)
    metrics_df = metrics_df.sort_values(["model_type", "hits_top10", "spearman_vs_growth"],
                                        ascending=[True, False, False])
    weights_df = pd.DataFrame(weight_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    model_artifact = {
        "algorithm": "regularized logistic regression with non-negative simplex weights",
        "alpha": DEFAULT_ALPHA,
        "training_features": "Jan-Jun 2024, relative to same months in 2023",
        "training_label": "top quartile of relative visitor-pressure growth, Jul-Dec 2024",
        "test_features": "Jan-Dec 2024",
        "test_outcome": "Jan-Aug 2025 relative visitor-pressure growth",
        "hit_rule": HIT_RULE,
        "k": K,
        "models": trained,
    }
    with (OUTPUT / "learned_models_2024.json").open("w", encoding="utf-8") as fh:
        json.dump(model_artifact, fh, ensure_ascii=False, indent=2)
    metrics_df.to_csv(OUTPUT / "learned_weight_validation_2025.csv", index=False)
    weights_df.to_csv(OUTPUT / "learned_weights_by_method.csv", index=False)
    predictions_df.to_csv(OUTPUT / "learned_model_top10_2025.csv", index=False)

    print("TRAIN: features Jan-Jun 2024; label Jul-Dec 2024; target = top quartile of relative visitor-pressure growth")
    print("TEST: features Jan-Dec 2024; outcome Jan-Aug 2025; no 2025 feature used in fitting")
    print(f"Training reference universe: {len(train_universe)} barrios; positive labels: {int(train_labels.sum())}")
    print(f"2025 evaluation universe: {len(test_universe)} barrios; positive labels: {int(test_labels.sum())}")
    print(f"Logistic model: non-negative simplex weights, fixed ridge alpha={DEFAULT_ALPHA}")
    print("\n2025 METRICS: learned models, fixed references, and baseline")
    print(metrics_df[["model_type", "method", "training_rows", "hits_top10", "chance_hits",
                      "baseline_hits", "hypergeom_p_vs_random", "spearman_vs_growth", "ranked_n"]]
          .to_string(index=False))
    print("\nLEARNED WEIGHTS")
    print(weights_df.pivot(index="method", columns="component", values="learned_weight")
          .round(3).fillna(0).to_string())
    print("\nTOP 10 FOR THE HIGHEST-HIT LEARNED METHOD")
    best_method = metrics_df[metrics_df["model_type"].eq("learned_logistic")].sort_values(
        ["hits_top10", "spearman_vs_growth"], ascending=False).iloc[0]["method"]
    print(predictions_df[predictions_df["method"].eq(best_method)].to_string(index=False))
    print("\nOUTPUTS")
    print(OUTPUT / "learned_weight_validation_2025.csv")
    print(OUTPUT / "learned_weights_by_method.csv")
    print(OUTPUT / "learned_model_top10_2025.csv")
    print(OUTPUT / "learned_models_2024.json")


if __name__ == "__main__":
    main()
