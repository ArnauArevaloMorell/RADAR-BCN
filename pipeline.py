"""RADAR-BCN | The validation pipeline in one function (used by the notebook and the tests).

    barrio-month visitors (T4) + city-month visitors (T1) + monthly mobility + population
        -> saturated set S (2023-2024 only) -> indicators (pressure, growth, mix, spillover, window = 2024)
        -> Emerging Touristification Index -> compare with the baseline on Jan-Aug 2025 (WBS 1.4.7)

Nothing dated after `train_months` is allowed to influence the index; test_pipeline.py proves it by rewriting 2025.
"""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

import eti as E
import indicators as I
import spillover as sp
import validation as V

REF_MONTHS = ("2023-01-01", "2024-12-01")        # defines "already saturated"
TRAIN_MONTHS = ("2024-01-01", "2024-12-01")      # indicator window: 2024 against the same months of 2023
TEST_MONTHS = ("2025-01-01", "2025-08-01")       # Jan-Aug 2025 against the same months of 2024
CHECK_REF = ("2023-01-01", "2023-12-01")         # weight check inside 2023-2024: 'saturated' judged on 2023 only
CHECK_TRAIN = ("2024-01-01", "2024-06-01")       # ... indicators on Jan-Jun 2024 (against Jan-Jun 2023)
CHECK_TEST = ("2024-07-01", "2024-12-01")        # ... truth = relative growth in Jul-Dec 2024
ALL_MONTHS = ("2023-01-01", "2025-08-01")        # everything the challenge data covers (WBS 1.5.1)
FINAL_WINDOW = ("2024-09-01", "2025-08-01")      # last 12 months, against the same months a year earlier


def run(pop: pd.DataFrame, tv_barrio: pd.DataFrame, tv_city: Optional[pd.DataFrame], flows_m: pd.DataFrame,
        ref=REF_MONTHS, train=TRAIN_MONTHS, test=TEST_MONTHS, k_saturated: int = 10,
        weights: Optional[dict] = None, saturated: Optional[Iterable[str]] = None, k: int = 10,
        rule: str = "top_quartile", variants: Optional[dict] = None) -> dict:
    """`variants` = {name: weights} compared in the validation; the FIRST one is the index being validated
    (default eti.VARIANTS, whose first entry is equal weights). Pass the weights the team fixed in advance first."""
    ref_m, train_m, test_m = (pd.date_range(*x, freq="MS") for x in (ref, train, test))
    vp = I.visitor_pressure_table(tv_barrio, pop)
    cp = I.city_pressure_table(tv_city, pop) if tv_city is not None else None

    # --- training side: only data dated <= the end of `train` is passed in (months outside are dropped explicitly)
    last = max(train_m.max(), ref_m.max())
    vp_tr = vp[vp["month"] <= last]
    cp_tr = cp[cp["month"] <= last] if cp is not None else None
    fm_tr = flows_m[flows_m["month"] <= last]
    sat = list(saturated) if saturated is not None else sp.pick_saturated(
        fm_tr, pop, ref_m, k=k_saturated, visitor_pressure=I.pressure_for_saturation(vp_tr))
    ind = I.build_indicators(vp_tr, cp_tr, train_m)
    spill = sp.summarise(sp.add_yoy(sp.spillover_table(fm_tr, pop, sat)), train_m)
    comp = E.assemble(ind, spill, sat)
    ranked = E.composite(comp, weights)

    # --- test side: truth = relative growth of visitor pressure over the test months
    truth = I.build_indicators(vp, cp, test_m)
    result = V.evaluate(comp, truth, k=k, rule=rule, variants=variants)
    main_w = next(iter(variants.values())) if variants else None
    return {"saturated": sat, "indicators": ind, "spillover": spill, "components": comp, "index": ranked,
            "truth": truth, "result": result, "sensitivity": V.rule_sensitivity(comp, truth, k=k, weights=main_w),
            "visitor_pressure": vp, "city_pressure": cp}


def run_weight_check(pop, tv_barrio, tv_city, flows_m, **kw) -> dict:
    """Follow-up Register R2, preventive action: test the indicator weightings on 2023-2024 data only, BEFORE the 2025
    validation. Same recipe as `run`, shifted back one year (train Jan-Jun 2024, test Jul-Dec 2024). Nothing dated 2025
    is read: a test rewrites 2025 and checks the result is identical. Equal weights stay the default unless the team
    decides otherwise and records it before reading the 2025 result."""
    return run(pop, tv_barrio, tv_city, flows_m, ref=CHECK_REF, train=CHECK_TRAIN, test=CHECK_TEST, **kw)


# --------------------------------------------------------------------------- WBS 1.5.1: recalculation with all data
def components_for(vp: pd.DataFrame, cp: Optional[pd.DataFrame], spill_t: pd.DataFrame, saturated: Iterable[str],
                   months) -> pd.DataFrame:
    """The four indicators over `months` (any set of months), joined, with the saturated flag. No ranking yet."""
    ind = I.build_indicators(vp, cp, months)
    return E.assemble(ind, sp.summarise(spill_t, months), saturated)


def halves(window) -> tuple:
    """Split a window of an even number of months into its first and second half (for the direction of travel)."""
    m = pd.date_range(*window, freq="MS") if isinstance(window, tuple) else pd.DatetimeIndex(window)
    if len(m) < 8 or len(m) % 2:
        raise ValueError("the window needs an even number of months, at least 8 (each half needs 4)")
    h = len(m) // 2
    return m[:h], m[h:]


def recalculate(pop: pd.DataFrame, tv_barrio: pd.DataFrame, tv_city: Optional[pd.DataFrame], flows_m: pd.DataFrame,
                ref=ALL_MONTHS, window=FINAL_WINDOW, k_saturated: int = 10, weights: Optional[dict] = None,
                saturated: Optional[Iterable[str]] = None) -> dict:
    """Same index as `run`, same fixed weights, but on ALL the data: 'already saturated' is judged on `ref` (whole
    period) and the indicators on `window` (default: the last 12 months, Sep 2024 - Aug 2025, against the year before).

    There is no test period any more, so this result cannot be validated; its credibility rests on the Jan-Aug 2025
    validation of the same recipe (`run`).  It also returns the pieces the outlook needs (`vp`, `cp`, `spill_t`).
    """
    ref_m, win = pd.date_range(*ref, freq="MS"), pd.date_range(*window, freq="MS")
    last = max(ref_m.max(), win.max())
    vp = I.visitor_pressure_table(tv_barrio, pop)
    cp = I.city_pressure_table(tv_city, pop) if tv_city is not None else None
    vp, flows_m = vp[vp["month"] <= last], flows_m[flows_m["month"] <= last]
    cp = cp[cp["month"] <= last] if cp is not None else None
    sat = list(saturated) if saturated is not None else sp.pick_saturated(
        flows_m, pop, ref_m, k=k_saturated, visitor_pressure=I.pressure_for_saturation(vp))
    spill_t = sp.add_yoy(sp.spillover_table(flows_m, pop, sat))
    comp = components_for(vp, cp, spill_t, sat, win)
    return {"saturated": sat, "window": win, "components": comp, "index": E.composite(comp, weights),
            "vp": vp, "cp": cp, "spill_t": spill_t, "weights": weights}
