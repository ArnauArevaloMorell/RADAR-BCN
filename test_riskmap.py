"""Tests for the risk levels and the map (WBS 1.5.4). FAKE geometry only. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

import riskmap as RM
import test_pipeline as TP


def toy_index(n=40):
    idx = pd.DataFrame({"eti": np.linspace(2, -2, n), "eti_eligible": True, "is_saturated": False},
                       index=[f"{i + 1:02d}" for i in range(n)])
    idx.loc["01", "is_saturated"] = True                       # highest score but already saturated
    idx.loc["40", "eti_eligible"] = False                      # lowest score, too small to rate
    return idx


def test_levels_follow_the_cuts_and_keep_saturated_and_unrated_apart():
    lv = RM.risk_levels(toy_index())
    assert lv["01"] == RM.SATURATED and lv["40"] == RM.NOT_RATED
    rated = lv[~lv.isin([RM.SATURATED, RM.NOT_RATED])]
    assert len(rated) == 38                                    # 40 - saturated - unrated
    counts = rated.value_counts()
    # 38 rated barris: cumulative shares 10% / 25% / 50% -> ranks <= 3.8, 9.5, 19
    assert counts["Very high"] == 3 and counts["High"] == 6 and counts["Moderate"] == 10 and counts["Low"] == 19
    assert lv["02"] == "Very high" and lv["39"] == "Low"       # best non-saturated ranks first
    assert list(lv.cat.categories) == RM.ORDER


def test_ties_do_not_break_the_cuts():
    idx = toy_index().assign(eti=1.0)
    rated = RM.risk_levels(idx)
    assert rated.value_counts()["Very high"] == 3


def test_geometry_loader_accepts_the_usual_column_names_and_crs(tmp_path):
    geo = RM.fake_geometry()
    for col, vals in (("BARRI", list(range(1, 74))), ("codi_barri", [f"{i:02d}" for i in range(1, 74)]),
                      ("Codi_Barri", [str(i) for i in range(1, 74)])):
        g = geo.reset_index(drop=True).assign(**{col: vals, "NOM": geo["name"].to_numpy()})[[col, "NOM", "geometry"]]
        p = tmp_path / f"{col}.geojson"
        g.to_crs(4326).to_file(p, driver="GeoJSON")             # real portals ship lon/lat
        out = RM.load_geometry(p)
        assert list(out.index) == [f"{i:02d}" for i in range(1, 74)]
        assert out.crs.to_epsg() == 25831
        assert out.loc["05", "name"] == "05"


def test_multipart_rows_are_dissolved_to_one_per_barri(tmp_path):
    geo = RM.fake_geometry().reset_index(drop=True)
    geo["BARRI"] = range(1, 74)
    extra = geo.iloc[[0]].copy()                                # a second polygon of barri 1
    extra["geometry"] = extra.translate(0, 20_000)
    p = tmp_path / "m.geojson"
    pd.concat([geo, extra]).pipe(lambda d: d.set_crs(25831, allow_override=True)).to_crs(4326).to_file(p, driver="GeoJSON")
    out = RM.load_geometry(p)
    assert len(out) == 73 and out.loc["01", "geometry"].geom_type == "MultiPolygon"


def test_loader_refuses_files_without_exactly_73_barris(tmp_path):
    geo = RM.fake_geometry().reset_index(drop=True)
    p = tmp_path / "a.geojson"
    geo.assign(BARRI=list(range(1, 73)) + [1]).to_crs(4326).to_file(p, driver="GeoJSON")     # barri 73 missing
    with pytest.raises(ValueError, match="73 barri numbers"):
        RM.load_geometry(p)
    p2 = tmp_path / "b.geojson"
    geo.assign(OTHER=1).to_crs(4326).to_file(p2, driver="GeoJSON")
    with pytest.raises(ValueError, match="no barri-code column"):
        RM.load_geometry(p2)


def test_map_draws_every_level_with_its_colour_and_a_legend_with_counts():
    import matplotlib
    matplotlib.use("Agg")
    tv, tc, fm, out = TP.full_run()
    idx = out["index"]
    lv = RM.risk_levels(idx)
    fig = RM.draw(RM.fake_geometry(), lv, "Risk map", schematic=True, label=["65", "32"])
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts[0].startswith("Very high") and any(t.startswith("Already saturated (10") for t in texts)
    total = sum(int(t.rsplit("(", 1)[1].rstrip(")")) for t in texts)
    assert total == 73
    assert "SCHEMATIC" in ax.get_title(loc="left")
    faces = {tuple(np.round(c.get_facecolor()[0], 3)) for c in ax.collections if len(c.get_facecolor())}
    assert len(faces) >= 5                                      # distinct colours actually painted
