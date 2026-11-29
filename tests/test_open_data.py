"""Tests for data_prep/open_data.py on FAKE files in the layouts of the public sources."""

import pandas as pd

from data_prep import open_data as O
from shared import barris as sp

POP = sp.load_population("data/public/Padro_population_by_neighbourhood_2023_2025.csv")
KEYS = O.name_codes(POP)


def test_iris_counts_requests_per_barri_day_type_and_area_from_split_date_columns(tmp_path):
    f = tmp_path / "2024_IRIS.csv"
    pd.DataFrame({"FITXA_ID": [1, 2, 3, 4], "TIPUS": ["Incidència", "Queixa", "Incidència", "Incidència"],
                  "AREA": ["Neteja", "Soroll", "Neteja", "Neteja"], "ANY_DATA_ALTA": [2024, 2024, 2024, 2022],
                  "MES_DATA_ALTA": [8, 8, 8, 8], "DIA_DATA_ALTA": [15, 15, 16, 15], "CODI_BARRI": ["31", "31", "3", "31"],
                  "BARRI": ["la Vila de Gràcia"] * 4, "CARRER": ["x"] * 4, "LATITUD": ["41.4"] * 4}) \
        .to_csv(f, index=False, sep=";", encoding="utf-8-sig")
    t, rep = O.aggregate_iris([f], KEYS)
    assert set(t.columns) == {"day", "barri", "type", "area", "element", "requests"}   # no address or coordinates kept
    r = t.set_index(["day", "barri", "type"])["requests"]
    assert r[("2024-08-15", "31", "Incidència")] == 1 and r[("2024-08-16", "03", "Incidència")] == 1
    assert t["requests"].sum() == 3                                                # the 2022 row is outside the years


def test_iris_barri_names_are_matched_when_there_is_no_code(tmp_path):
    f = tmp_path / "2025_IRIS.csv"
    pd.DataFrame({"TIPUS": ["Queixa"], "AREA": ["Soroll"], "DATA_ALTA": ["03/06/2025"],
                  "BARRI": ["el Poble Sec"]}).to_csv(f, index=False)
    t, _ = O.aggregate_iris([f], KEYS)
    assert t["barri"].tolist() == ["11"] and t["day"].tolist() == ["2025-06-03"]


def test_iris_codes_are_read_as_codes_even_when_many_requests_have_no_location(tmp_path):
    f = tmp_path / "2026_IRIS.csv"
    n = 10
    pd.DataFrame({"TIPUS": ["Incidència"] * n, "AREA": ["Neteja"] * n, "ANY_DATA_ALTA": ["2026"] * n,
                  "MES_DATA_ALTA": ["1"] * n, "DIA_DATA_ALTA": ["5"] * n,
                  "CODI_BARRI": ["1", "", "", "", "73", "", "", "", "", "31"],       # 60% without a location
                  "BARRI": ["el Raval", "", "", "", "Vallbona", "", "", "", "", "la Vila de Gràcia"]}).to_csv(f, index=False)
    t, rep = O.aggregate_iris([f], KEYS)
    assert sorted(t["barri"]) == ["01", "31", "73"] and t["day"].unique().tolist() == ["2026-01-05"]
    assert any("diagnostics" in r for r in rep)


