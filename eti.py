"""RADAR-BCN | WBS 1.4.5 / 1.4.6 / 1.4.8 | Baseline, Emerging Touristification Index (ETI), ranking.

ETI = weighted mean of four robust z-scores (visitor pressure, growth, visitor mix, spillover).

Design rules (so the 2025 validation stays honest):
* WEIGHTS ARE FIXED BEFORE LOOKING AT 2025.  Default = equal weights; nothing here is fitted.  Variants (drop one
  component, one component alone) are provided to be REPORTED, not to be picked by their 2025 score.
* A barri gets an index if at least `min_components` of the 4 components exist (weights renormalised over the
  available ones) - this is what lets the index cover >= 95% of barris (Charter objective 4).
* Two rankings, because they answer different questions:
    rank_all       every eligible barri, pressure included  -> compared with the baseline (fair universe)
    emerging_rank  eligible AND not already saturated       -> "which barris are on track to saturate?" (objective 1/2)
* Baseline (WBS 1.4.5) = rank by CURRENT visitor pressure, the simplest thing a city council would do.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

COMPONENTS = ("pressure", "growth", "mix", "spill")
Z_COLS = {"pressure": "pressure_z", "growth": "growth_z", "mix": "mix_z", "spill": "spillover_z"}
DEFAULT_WEIGHTS = {c: 1.0 for c in COMPONENTS}
CIUTAT_VELLA = ("01", "02", "03", "04")            # district 1; the other 69 barris are "outside Ciutat Vella"

VARIANTS = {
    "ETI (equal weights)": DEFAULT_WEIGHTS,
    "ETI without pressure": {"pressure": 0, "growth": 1, "mix": 1, "spill": 1},
    "growth only": {"pressure": 0, "growth": 1, "mix": 0, "spill": 0},
    "mix only": {"pressure": 0, "growth": 0, "mix": 1, "spill": 0},
    "spillover only": {"pressure": 0, "growth": 0, "mix": 0, "spill": 1},
}


def assemble(ind: pd.DataFrame, spill: pd.DataFrame, saturated: Iterable[str],
             min_months_spill: int = 4, max_censoring: float = 0.5) -> pd.DataFrame:
    """Join the visitor indicators (indicators.build_indicators) with the spillover summary (spillover.summarise).

    A spillover value from a barri with too few months or heavy censoring is dropped (NaN), not trusted.
    """
    s = spill[["spillover_z", "censoring_rate", "n_months"]].rename(
        columns={"censoring_rate": "spill_censoring", "n_months": "spill_months"})
    c = ind.join(s, how="outer")
    bad = (c["spill_censoring"] > max_censoring) | (c["spill_months"].fillna(0) < min_months_spill)
    c["spillover_z"] = c["spillover_z"].where(~bad)
    c["is_saturated"] = c.index.isin(list(saturated))
    c["eligible_visitors"] = c["eligible_visitors"].fillna(False).astype(bool)
    return c


def composite(comp: pd.DataFrame, weights: Optional[dict] = None, min_components: int = 3,
              name: str = "eti") -> pd.DataFrame:
    """Add `<name>`, `<name>_n_components`, `<name>_eligible`, rank_all and emerging_rank to `comp`."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    cols = [c for c in COMPONENTS if w[c] > 0]
    z = comp[[Z_COLS[c] for c in cols]]
    wt = np.array([w[c] for c in cols], dtype=float)
    avail = z.notna().to_numpy()
    num = np.nansum(z.to_numpy() * wt, axis=1)
    den = (avail * wt).sum(axis=1)
    out = comp.copy()
    out[name] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    out[f"{name}_n_components"] = avail.sum(axis=1)
    need = min(min_components, len(cols))
    out[f"{name}_eligible"] = out["eligible_visitors"] & (out[f"{name}_n_components"] >= need) & out[name].notna()
    ok = out[name].where(out[f"{name}_eligible"])
    out[f"{name}_rank_all"] = ok.rank(ascending=False, method="min")
    out[f"{name}_emerging_rank"] = ok.where(~out["is_saturated"]).rank(ascending=False, method="min")
    return out


def baseline_scores(comp: pd.DataFrame) -> pd.Series:
    """WBS 1.4.5: the simple baseline ranks barris by current visitor pressure (window mean, per resident)."""
    return comp["visitor_pressure"].where(comp["eligible_visitors"]).rename("baseline_pressure")


def coverage(comp: pd.DataFrame, col: str = "eti", total: int = 73) -> float:
    """Share of the 73 barris with an index value (Charter objective 4 needs >= 95%)."""
    return float(comp[col].notna().sum() / total)
