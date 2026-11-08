"""Tests for WBS 1.4.4. Run:  python -m pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spillover as sp
from make_synthetic import PLANTED_EMERGING, PLANTED_SATURATED, make_synthetic_flows

POP_PATH = Path(__file__).parent / "data" / "public" / "Padro_population_by_neighbourhood_2023_2025.csv"


@pytest.fixture(scope="module")
def pop():
    return sp.load_population(POP_PATH)


@pytest.fixture(scope="module")
def synth(pop):
    raw = make_synthetic_flows(pop)
    return sp.monthly_flows(sp.standardise_flows(raw))


def toy_pop(codes, population=10_000):
    return pd.DataFrame([{"neighbourhood_code": c, "neighbourhood_name": c, "year": y, "resident_population": population}
                         for c in codes for y in (2023, 2024)])


def toy_flows(rows):
    return pd.DataFrame(rows, columns=["month", "origin", "dest", "trips"]).assign(
        month=lambda d: pd.to_datetime(d["month"]))


def test_population_file_is_complete(pop):
    assert pop["neighbourhood_code"].nunique() == 73
    assert pop.groupby("year").size().eq(73).all()
    assert set(sp.VALID_CODES) == set(pop["neighbourhood_code"])


def test_spill_share_on_a_toy_example():
    # S = {A}. Inbound to C: 30 from A + 70 from B -> share 0.30. Inbound to B: 40 from A -> share 1.0
    f = toy_flows([("2024-01-01", "A", "C", 30), ("2024-01-01", "B", "C", 70), ("2024-01-01", "A", "B", 40)])
    t = sp.spillover_table(f, toy_pop(["A", "B", "C"]), ["A"], min_pop=1, n_origins=3)
    r = t.set_index("dest")
    assert r.loc["C", "spill_share"] == pytest.approx(0.30)
    assert r.loc["B", "spill_share"] == pytest.approx(1.0)
    assert r.loc["C", "spill_per_1k"] == pytest.approx(30 / 10_000 * 1000)
    assert not r.loc["B", "is_saturated"] and not r.loc["C", "is_saturated"]
    assert r.loc["B", "spill_trips"] == 40 and r.loc["C", "inbound_trips"] == 100


def test_origin_equal_destination_never_counts_as_spillover():
    f = toy_flows([("2024-01-01", "A", "A", 999), ("2024-01-01", "B", "A", 10)])
    t = sp.spillover_table(f, toy_pop(["A", "B"]), ["A"], min_pop=1, n_origins=2)
    assert t.set_index("dest").loc["A", "spill_trips"] == 0


def test_censoring_rate_counts_zero_and_missing_origins():
    # dest D has 4 possible origins; only 1 reports a flow -> 3/4 censored
    f = toy_flows([("2024-01-01", "A", "D", 50), ("2024-01-01", "B", "D", 0)])
    t = sp.spillover_table(f, toy_pop(list("ABCD")), ["A"], min_pop=1, n_origins=5)
    assert t.set_index("dest").loc["D", "censoring_rate"] == pytest.approx(0.75)


def test_yoy_compares_same_month_of_previous_year():
    rows = []
    for m, share_flow in [("2023-03-01", 10), ("2023-04-01", 90), ("2024-03-01", 30), ("2024-04-01", 90)]:
        rows += [(m, "S", "J", share_flow), (m, "X", "J", 100 - share_flow),
                 (m, "S", "K", 20), (m, "X", "K", 80)]
    f = toy_flows(rows)
    t = sp.add_yoy(sp.spillover_table(f, toy_pop(["S", "X", "J", "K"]), ["S"], min_pop=1, n_origins=4))
    j_mar = t[(t["dest"] == "J") & (t["month"] == "2024-03-01")].iloc[0]
    j_apr = t[(t["dest"] == "J") & (t["month"] == "2024-04-01")].iloc[0]
    assert j_mar["share_yoy_pp"] == pytest.approx(20.0)      # 0.10 -> 0.30, not vs. February
    assert j_apr["share_yoy_pp"] == pytest.approx(0.0)       # 0.90 -> 0.90


def test_saturated_set_has_no_lookahead(synth, pop):
    ref = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    base = sp.pick_saturated(synth, pop, ref, k=10)
    tampered = synth.copy()
    tampered.loc[tampered["month"] >= "2025-01-01", "trips"] *= 100      # wreck 2025
    assert sp.pick_saturated(tampered, pop, ref, k=10) == base


def test_tiny_populations_are_never_saturated_and_never_eligible(synth, pop):
    ref = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    sat = sp.pick_saturated(synth, pop, ref, k=73)             # ask for everything
    small = pop[(pop["year"] == 2025) & (pop["resident_population"] < sp.DEFAULT_MIN_POP)]["neighbourhood_code"]
    assert len(small) > 0 and not set(sat) & set(small)
    t = sp.add_yoy(sp.spillover_table(synth, pop, sat[:10]))
    s = sp.summarise(t, pd.date_range("2024-01-01", "2024-08-01", freq="MS"))
    assert not s.loc[s.index.isin(small), "eligible"].any()


def test_pipeline_recovers_planted_story(synth, pop):
    ref = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    sat = sp.pick_saturated(synth, pop, ref, k=10)
    # 8/10, not 10/10, on purpose: a per-resident ranking is size-biased, so the two largest planted
    # areas (Sagrada Familia, Vila de Gracia, >50k residents) lose their slot to mid-size areas.
    # This is a property of "visitors per resident" itself (see README, open decision #1).
    assert len(set(sat) & set(PLANTED_SATURATED)) >= 8

    t = sp.add_yoy(sp.spillover_table(synth, pop, sat))
    s = sp.summarise(t, pd.date_range("2024-01-01", "2024-08-01", freq="MS"))
    top10 = set(s.head(10).index)
    assert len(top10 & set(PLANTED_EMERGING)) >= 6

    target = sp.proxy_target_growth(synth, pop, pd.date_range("2025-01-01", "2025-08-01", freq="MS"))
    chk = sp.signal_check(s, target, k=10)
    assert chk["spearman"] > 0.3
    assert chk["topk_hits"] > chk["topk_hits_expected_by_chance"] + 2
