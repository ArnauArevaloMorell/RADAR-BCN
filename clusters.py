"""RADAR-BCN | WBS 1.4.9 | Neighbourhood clusters: which barris behave alike?

Clusters are for UNDERSTANDING (profile sheets, recommendations), not for ranking: they use the same four
indicator z-scores as the index, plus optionally how seasonal each barri's visitor pressure is (the mentor asked
for a seasonal view).  k-means on standardised features, because it is simple to explain to the City Council.

Choices and honesty:
* k is chosen from K_RANGE by silhouette, but only among k whose clusters are STABLE (mean adjusted Rand index
  over bootstrap refits >= MIN_STABILITY).  With 73 points clusters are rarely sharply separated: `quality`
  reports silhouette and stability, and says "weak" when silhouette < 0.25.  Do not present weak clusters as types.
* Barris that are not eligible (tiny population, heavy suppression) or have a missing feature are assigned to the
  nearest centroid using the features they have (`assigned_not_fitted=True`); they never move a centroid.
* Cluster names are generated from the centroids by a fixed rule (largest |mean z| components), so they can be
  checked; rename them by hand in the report if the team prefers.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

import indicators as I

FEATURES = ["pressure_z", "growth_z", "mix_z", "spillover_z"]
K_RANGE = range(3, 8)
MIN_STABILITY = 0.6
WEAK_SILHOUETTE = 0.25
NAMES = {  # (feature, sign) -> phrase used in the label
    ("pressure_z", 1): "high visitor pressure", ("pressure_z", -1): "low visitor pressure",
    ("growth_z", 1): "fast growth", ("growth_z", -1): "slow growth",
    ("mix_z", 1): "mix shifting to international/tourist", ("mix_z", -1): "mix shifting to regional/day-trip",
    ("spillover_z", 1): "receiving spillover", ("spillover_z", -1): "little spillover",
    ("seasonality_z", 1): "very seasonal", ("seasonality_z", -1): "flat across the year",
}


def seasonality(vp: pd.DataFrame, months: Iterable) -> pd.Series:
    """Std of log visitor pressure over the window months, per barri (higher = more seasonal), robust-z'd."""
    w = vp[vp["month"].isin(pd.DatetimeIndex(months)) & (vp["visitor_pressure"] > 0)]
    s = np.log(w["visitor_pressure"]).groupby(w["barrio"]).std()
    out = I.robust_z(s)
    out.index.name = "neighbourhood_code"
    return out.rename("seasonality_z")


def _fit(X: np.ndarray, k: int, seed: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)


def stability(X: np.ndarray, k: int, ref_labels: np.ndarray, n_boot: int = 30, seed: int = 0) -> float:
    """Mean ARI between the reference labels and labels from refits on bootstrap resamples (predicted on all rows)."""
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        km = KMeans(n_clusters=k, n_init=5, random_state=int(rng.integers(1 << 30))).fit(X[idx])
        aris.append(adjusted_rand_score(ref_labels, km.predict(X)))
    return float(np.mean(aris))


def choose_k(X: np.ndarray, k_range=K_RANGE, seed: int = 0, n_boot: int = 30) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = _fit(X, k, seed)
        rows.append({"k": k, "silhouette": float(silhouette_score(X, km.labels_)),
                     "stability_ari": stability(X, k, km.labels_, n_boot, seed), "inertia": float(km.inertia_)})
    t = pd.DataFrame(rows)
    stable = t[t["stability_ari"] >= MIN_STABILITY]
    t["chosen"] = False
    if len(stable):                                   # best silhouette among the stable k
        pick = stable.sort_values(["silhouette", "stability_ari"], ascending=False).index[0]
    else:                                             # nothing is stable: take the most stable and let `quality` say so
        pick = t["stability_ari"].idxmax()
    t.loc[pick, "chosen"] = True
    return t


def label_cluster(centroid: pd.Series, threshold: float = 0.5, top: int = 3) -> str:
    strong = centroid[centroid.abs() >= threshold].reindex(centroid[centroid.abs() >= threshold].abs()
                                                           .sort_values(ascending=False).index).head(top)
    if strong.empty:
        return "around the city average"
    return " + ".join(NAMES[(f, 1 if v > 0 else -1)] for f, v in strong.items())


def cluster_barris(index: pd.DataFrame, features=FEATURES, k: Optional[int] = None, seed: int = 0,
                   eligible_col: str = "eti_eligible", n_boot: int = 30) -> dict:
    """Cluster the barris. `index` = eti.composite output (z-score columns + eligibility), optionally with
    `seasonality_z` joined on.  Returns {assignments, profiles, k_table, quality}."""
    feats = [f for f in features if f in index.columns]
    df = index[feats].copy()
    base = index[eligible_col].fillna(False).to_numpy() if eligible_col in index else np.ones(len(index), bool)
    complete = df.notna().all(axis=1).to_numpy() & base
    X = df[complete].to_numpy()
    if len(X) < max(K_RANGE) * 3:
        raise ValueError(f"only {len(X)} barris with all features: too few to cluster")
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    k_table = choose_k(Z, seed=seed, n_boot=n_boot) if k is None else None
    k = int(k_table.loc[k_table["chosen"], "k"].iloc[0]) if k is None else k
    km = _fit(Z, k, seed)
    # order clusters by size so labels are stable across runs
    order = pd.Series(km.labels_).value_counts().index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    lab = pd.Series(km.labels_).map(remap).to_numpy()
    centers = pd.DataFrame(km.cluster_centers_ * sd + mu, columns=feats).loc[order].reset_index(drop=True)

    out = pd.DataFrame({"cluster": np.nan, "assigned_not_fitted": False}, index=df.index)
    out.loc[complete, "cluster"] = lab
    rest = ~complete & df.notna().any(axis=1).to_numpy()
    for i in np.flatnonzero(rest):                               # nearest centroid on the features this barri has
        row = df.iloc[i]
        ok = row.notna().to_numpy()
        d = ((centers.loc[:, np.array(feats)[ok]].to_numpy() - row.to_numpy()[ok]) ** 2).sum(axis=1)
        out.iloc[i, out.columns.get_loc("cluster")] = int(np.argmin(d))
        out.iloc[i, out.columns.get_loc("assigned_not_fitted")] = True
    out["cluster"] = out["cluster"].astype("Int64")

    cl_label = {c: label_cluster(centers.loc[c]) for c in centers.index}
    out["cluster_label"] = out["cluster"].map(cl_label)
    prof = centers.round(2).assign(n=out["cluster"].value_counts().reindex(centers.index).fillna(0).astype(int),
                                   label=pd.Series(cl_label))
    if "is_saturated" in index.columns:
        prof["share_saturated"] = out.join(index["is_saturated"]).groupby("cluster")["is_saturated"].mean().reindex(prof.index)
    sil = float(silhouette_score(Z, lab))
    stab = float(stability(Z, k, lab, n_boot, seed)) if n_boot else np.nan
    quality = {"k": k, "silhouette": sil, "stability_ari": stab,
               "verdict": "weak: do not present these as distinct types" if sil < WEAK_SILHOUETTE else "usable",
               "n_clustered": int(complete.sum()), "n_assigned_not_fitted": int(out["assigned_not_fitted"].sum()),
               "n_unassigned": int(out["cluster"].isna().sum())}
    return {"assignments": out, "profiles": prof, "k_table": k_table, "quality": quality, "features": feats}


def closest_to_centre(index: pd.DataFrame, res: dict, names: pd.Series, n: int = 3) -> dict:
    """The n barris nearest each cluster centre: the natural examples for a profile sheet."""
    feats, prof = res["features"], res["profiles"]
    a = res["assignments"]
    out = {}
    for c in prof.index:
        members = a.index[(a["cluster"] == c) & ~a["assigned_not_fitted"]]
        d = ((index.loc[members, feats] - prof.loc[c, feats].astype(float)) ** 2).sum(axis=1)
        out[c] = [names.get(m, m) for m in d.nsmallest(n).index]
    return out
