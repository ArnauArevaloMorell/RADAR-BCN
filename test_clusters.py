"""Tests for the neighbourhood clusters (WBS 1.4.9). FAKE data only. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

import clusters as CL
import make_synthetic as S
import test_pipeline as TP


def blobs(n=24, seed=0, sep=4.0):
    rng = np.random.default_rng(seed)
    centres = np.array([[sep, 0, 0, 0], [0, sep, 0, sep], [-sep, -sep, 0, 0]], dtype=float)
    X = np.vstack([c + rng.normal(0, 0.5, (n, 4)) for c in centres])
    truth = np.repeat([0, 1, 2], n)
    idx = pd.DataFrame(X, columns=CL.FEATURES, index=[f"{i:02d}" for i in range(len(X))])
    idx["eti_eligible"] = True
    return idx, truth


def test_three_separated_groups_are_found_and_stable():
    idx, truth = blobs()
    res = CL.cluster_barris(idx)
    assert res["quality"]["k"] == 3 and res["quality"]["verdict"] == "usable"
    assert adjusted_rand_score(truth, res["assignments"]["cluster"].astype(int)) > 0.95
    assert res["quality"]["stability_ari"] > 0.9


def test_same_seed_same_clusters_and_clusters_ordered_by_size():
    idx, _ = blobs()
    idx = idx.iloc[:-10]                                   # make the groups unequal in size
    a, b = CL.cluster_barris(idx, k=3), CL.cluster_barris(idx, k=3)
    assert a["assignments"]["cluster"].equals(b["assignments"]["cluster"])
    sizes = a["profiles"]["n"].tolist()
    assert sizes == sorted(sizes, reverse=True)


def test_ineligible_or_incomplete_barris_are_assigned_but_never_move_a_centroid():
    idx, _ = blobs()
    extra = pd.DataFrame({"pressure_z": [3.5, 9.0], "growth_z": [0.2, np.nan], "mix_z": [0.0, 0.0],
                          "spillover_z": [0.1, 0.0], "eti_eligible": [False, True]}, index=["xa", "xb"])
    base = CL.cluster_barris(idx, k=3)
    more = CL.cluster_barris(pd.concat([idx, extra]), k=3)
    pd.testing.assert_frame_equal(base["profiles"][CL.FEATURES], more["profiles"][CL.FEATURES])
    a = more["assignments"]
    assert a.loc[["xa", "xb"], "assigned_not_fitted"].all() and a.loc[["xa", "xb"], "cluster"].notna().all()
    assert not a.loc[idx.index, "assigned_not_fitted"].any()
    # xa sits next to the high-pressure group
    assert a.loc["xa", "cluster"] == a.loc[idx.index[0], "cluster"]


def test_weak_clusters_are_called_weak():
    rng = np.random.default_rng(1)
    idx = pd.DataFrame(rng.normal(0, 1, (70, 4)), columns=CL.FEATURES, index=[f"{i:02d}" for i in range(70)])
    idx["eti_eligible"] = True
    res = CL.cluster_barris(idx)
    assert res["quality"]["verdict"].startswith("weak")


def test_labels_come_from_the_centroid_by_a_fixed_rule():
    c = pd.Series({"pressure_z": 3.0, "growth_z": 0.1, "mix_z": -0.8, "spillover_z": 1.2})
    assert CL.label_cluster(c) == "high visitor pressure + receiving spillover + mix shifting to regional/day-trip"
    assert CL.label_cluster(c, top=2) == "high visitor pressure + receiving spillover"
    assert CL.label_cluster(pd.Series({"pressure_z": 0.1, "growth_z": -0.2})) == "around the city average"
    assert CL.label_cluster(pd.Series({"growth_z": -1.5})) == "slow growth"


def test_too_few_barris_raises():
    idx, _ = blobs(n=3)
    with pytest.raises(ValueError, match="too few"):
        CL.cluster_barris(idx)


def test_synthetic_story_shows_up_in_the_clusters():
    """Saturated, emerging and the rest separate on the fake data (planted: proves the code, not Barcelona)."""
    tv, tc, fm, out = TP.full_run()
    idx = out["index"]
    res = CL.cluster_barris(idx)
    a = res["assignments"]["cluster"]
    assert a.notna().all()
    sat_mode = a[S.PLANTED_SATURATED].mode().iloc[0]
    emg_mode = a[S.PLANTED_EMERGING].mode().iloc[0]
    assert sat_mode != emg_mode
    assert (a[S.PLANTED_SATURATED] == sat_mode).sum() >= 8
    assert (a[S.PLANTED_EMERGING] == emg_mode).sum() >= 6


def test_seasonality_feature_is_higher_for_a_seasonal_barri():
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    rows = []
    for b, amp in (("01", 0.0), ("02", 0.5), ("03", 0.1), ("04", 0.3)):
        for i, m in enumerate(months):
            rows.append({"barrio": b, "month": m, "visitor_pressure": np.exp(amp * np.sin(i / 12 * 2 * np.pi))})
    z = CL.seasonality(pd.DataFrame(rows), months)
    assert z.idxmax() == "02" and z.idxmin() == "01"
