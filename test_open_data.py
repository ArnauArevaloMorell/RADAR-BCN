"""Tests for open_data.py on FAKE files in the layouts of the public sources."""
import gzip

import pandas as pd

import open_data as O
import spillover as sp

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


def test_hut_register_gives_licences_and_places_per_barri(tmp_path):
    f = tmp_path / "hut.csv"
    pd.DataFrame({"N_EXPEDIENT": ["a", "b", "c"], "CODI_BARRI": ["2", "2", "68"], "NUMERO_PLACES": ["4", "6", "2"]}).to_csv(f, index=False)
    t, _ = O.aggregate_hut(f, KEYS)
    t = t.set_index("barri")
    assert t.loc["02", "hut_licences"] == 2 and t.loc["02", "hut_places"] == 10 and t.loc["68", "hut_licences"] == 1


def test_airbnb_listings_and_reviews_per_barri(tmp_path):
    lst = tmp_path / "2025-06-12_listings.csv.gz"
    with gzip.open(lst, "wt", encoding="utf-8") as fh:
        pd.DataFrame({"id": ["1", "2", "3"], "neighbourhood_cleansed": ["la Barceloneta", "la Barceloneta", "el Raval"],
                      "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
                      "license": ["HUTB-012345", "", "Exempt"], "availability_365": ["300", "10", "200"],
                      "number_of_reviews_ltm": ["12", "0", "3"], "host_name": ["x", "y", "z"]}).to_csv(fh, index=False)
    rv = tmp_path / "2025-06-12_reviews.csv"
    pd.DataFrame({"listing_id": ["1", "1", "3", "9"], "date": ["2024-07-02", "2024-07-20", "2023-12-24", "2024-07-01"]}).to_csv(rv, index=False)
    t, m, _ = O.aggregate_airbnb(lst, rv, KEYS)
    t = t.set_index("barri")
    assert t.loc["03", "listings"] == 2 and t.loc["03", "licence_number"] == 1 and t.loc["03", "no_licence_number"] == 1
    assert t.loc["01", "exempt"] == 1 and t.loc["03", "available_180d_plus"] == 1
    assert "host_name" not in t.columns
    mm = m.set_index(["barri", "month"])["reviews"]
    assert mm[("03", "2024-07")] == 2 and mm[("01", "2023-12")] == 1 and len(m) == 2      # listing 9 is unknown


def test_zoning_layer_gives_the_share_of_each_barri_in_each_class(tmp_path):
    import geopandas as gpd
    b = gpd.read_file("data/public/barris.geojson")
    b["code"] = b["BARRI"].astype(str).str.zfill(2)
    z = b[b["code"].isin(["01", "02"])][["geometry"]].copy()
    z["intensitat"] = ["Alta", "Mitjana"]
    f = tmp_path / "zones.gpkg"
    z.to_file(f, driver="GPKG")
    t, _ = O.aggregate_zones(f, "data/public/barris.geojson", "intensity")
    s = t[t["kind"] == "share"].set_index(["barri", "cls"])["value"]
    assert abs(s[("01", "Alta")] - 1) < 0.01 and abs(s[("02", "Mitjana")] - 1) < 0.01
    assert ("01", "Mitjana") not in s.index or s[("01", "Mitjana")] < 0.01


def test_a_numeric_score_layer_gives_an_area_weighted_mean_per_barri(tmp_path):
    import geopandas as gpd
    b = gpd.read_file("data/public/barris.geojson")
    b["code"] = b["BARRI"].astype(str).str.zfill(2)
    z = b[b["code"].isin(["01", "02"])][["geometry"]].copy()
    z["index_pressio"] = [0.9, 0.3]
    f = tmp_path / "score.gpkg"
    z.to_file(f, driver="GPKG")
    t, _ = O.aggregate_zones(f, "data/public/barris.geojson", "effects")
    m = t[(t["kind"] == "mean") & (t["field"] == "index_pressio")].set_index("barri")["value"]
    assert abs(m["01"] - 0.9) < 0.01 and abs(m["02"] - 0.3) < 0.01
    cov = t[t["kind"] == "coverage"].set_index("barri")["value"]
    assert cov["01"] > 0.98


def test_points_of_interest_are_counted_per_barri_and_category(tmp_path):
    f = tmp_path / "pics.csv"
    pd.DataFrame({"name": ["a", "b", "c"], "addresses_neighborhood_id": ["2", "2", "6"],
                  "secondary_filters_name": ["Museus", "Monuments", "Monuments"]}).to_csv(f, index=False)
    t, _ = O.aggregate_poi(f, KEYS)
    a = t[t["category"] == "all"].set_index("barri")["points"]
    assert a["02"] == 2 and a["06"] == 1


def test_airbnb_page_parser_finds_the_latest_barcelona_snapshot():
    html = ('<a href="https://data.insideairbnb.com/spain/catalonia/barcelona/2025-03-10/data/listings.csv.gz">'
            '<a href="https://data.insideairbnb.com/spain/catalonia/barcelona/2025-06-12/data/listings.csv.gz">'
            '<a href="https://data.insideairbnb.com/spain/catalonia/barcelona/2025-06-12/visualisations/reviews.csv">'
            '<a href="https://data.insideairbnb.com/spain/catalonia/madrid/2025-09-01/data/listings.csv.gz">')
    links = O.airbnb_links(html)
    assert links["date"] == "2025-06-12" and "visualisations/reviews.csv" in links and "data/listings.csv.gz" in links


def test_licence_classes():
    assert O.license_class("HUTB-001234") == "licence number" and O.license_class("") == "no licence number"
    assert O.license_class("Exempt") == "exempt"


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


def test_airbnb_calendar_gives_the_share_of_nights_already_taken_per_barri(tmp_path):
    lst = tmp_path / "2025-03-10_listings.csv.gz"
    with gzip.open(lst, "wt", encoding="utf-8") as fh:
        pd.DataFrame({"id": ["1", "2", "3"], "neighbourhood_cleansed": ["la Barceloneta", "la Barceloneta", "el Raval"]}).to_csv(fh, index=False)
    cal = tmp_path / "2025-03-10_calendar.csv.gz"
    with gzip.open(cal, "wt", encoding="utf-8") as fh:
        pd.DataFrame({"listing_id": ["1", "2", "3", "1", "2", "9"], "date": ["2025-04-01"] * 3 + ["2025-04-02"] * 2 + ["2025-04-01"],
                      "available": ["f", "t", "f", "f", "f", "f"], "price": ["$1"] * 6}).to_csv(fh, index=False)
    g, _ = O.aggregate_airbnb_calendar(cal, lst, KEYS)
    g = g.set_index(["day", "barri"])
    assert g.loc[("2025-04-01", "03"), "listings"] == 2 and g.loc[("2025-04-01", "03"), "unavailable_share"] == 0.5
    assert g.loc[("2025-04-02", "03"), "unavailable_share"] == 1.0 and g.loc[("2025-04-01", "01"), "unavailable_share"] == 1.0
    assert (g["snapshot"] == "2025-03-10").all() and "price" not in g.columns
