"""RADAR-BCN | Barri basics: official codes, the resident register, and the minimum size to be rated."""
from __future__ import annotations

import pandas as pd

DEFAULT_MIN_POP = 5_000          # risk R9: tiny populations inflate per-resident ratios
VALID_CODES = [f"{i:02d}" for i in range(1, 74)]   # official barri numbering, 73 areas


def load_population(path) -> pd.DataFrame:
    """Open Data BCN padro file -> [neighbourhood_code, neighbourhood_name, year, resident_population]."""
    df = pd.read_csv(path, dtype={"neighbourhood_code": str}, encoding="utf-8-sig")
    df["year"] = pd.to_datetime(df["reference_date"]).dt.year
    return df[["neighbourhood_code", "neighbourhood_name", "year", "resident_population"]]
