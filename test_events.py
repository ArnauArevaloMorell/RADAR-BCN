"""Tests for events.py (FAKE data only). Run: pytest -q test_events.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import codes as C
import events as EV
import make_synthetic_events as ME
import periods as PR
import spillover as sp
import tourism as TM

ROOT = Path(__file__).resolve().parent

TEST_REGISTER = """key,venue,lat,lon,setting,attendance_per_day,source,check
primavera,Parc del Forum,41.4112,2.2254,open-air festival site (8 m outside barri 70: the city-edge case),,test fixture,ok
festa_gracia,Placa de la Vila de Gracia,41.4036,2.1565,street festival,,test fixture,ok
sonar,Fira Montjuic,41.3743,2.1500,trade-fair venue,,test fixture,ok
mwc,Fira Gran Via (L'Hospitalet),41.3544,2.1280,trade-fair venue outside Barcelona,,test fixture,ok
"""

CFG = dict(ref_days=35, min_window_coverage=0.8, n_placebo=12, min_placebo=8, ring_edges_km=EV.RING_EDGES_KM)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    pr = PR.load_config("periods_config.json")
    pop = sp.load_population(pr["paths"]["population"])
    cal = PR.load_calendar(pr["calendar"])
    geo = EV.load_geometry("data/public/barris.geojson")
    # A fixed register for the tests, so they check the code, not the venue data in
    # data/public/event_register.csv (which the team edits; see test_register_venues_resolve).
    reg_path = tmp_path_factory.mktemp("reg") / "event_register.csv"
    reg_path.write_text(TEST_REGISTER, encoding="utf-8")
    reg = EV.load_register(reg_path)
    p = ME.write_synthetic_events(tmp_path_factory.mktemp("ev"), pop, cal, geo, reg)
    cmap = C.load_codemap(p["codemap"])
    b, c = PR.daily_panel(TM.load_barrio_day(p["tourism_zip"], cmap), TM.load_city_day(p["tourism_zip"]), pop)
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    inst = EV.event_instances(cal, reg, geo)
    inst = inst[inst["year"] == 2024]
    od = pd.read_csv(p["mobility_daily"], dtype={"origin": str, "dest": str}, parse_dates=["day"])
    od["trips"] = od[["Internacional", "Nacional", "Regional"]].sum(axis=1)
    return dict(geo=geo, reg=reg, cal=cal, b=b, c=c, cat=cat, inst=inst, od=od[od["trips"] > 0],
                elig=sorted(latest[latest >= sp.DEFAULT_MIN_POP].index))


def test_venue_lands_in_the_barri_the_calendar_says(world):
    inst = world["inst"]
    for key, barri, basis in (("primavera", "70", "nearest"), ("festa_gracia", "31", "contains")):
        row = inst.loc[inst["key"] == key].iloc[0]
        assert row["host"] == barri and row["host_basis"] == basis
    assert inst.loc[inst["key"] == "primavera", "venue_status"].iloc[0].startswith("city edge")
    assert (inst.loc[inst["key"] == "primavera", "scope_check"] == "scope = computed host").all()


def test_external_venue_gets_the_nearest_barri_as_gateway_host(world):
    row = world["inst"].query("key == 'mwc'").iloc[0]
    assert row["host"] == "13" and row["host_basis"] == "nearest" and row["venue_status"].startswith("outside Barcelona")
    assert 300 < row["host_dist_m"] < 600                      # Fira Gran Via is ~450 m from la Marina de Port
    d = EV.venue_distances(world["geo"], row["lat"], row["lon"])
    assert d["host"].sum() == 1 and d.loc["13", "dist_km"] > 0
    assert EV.assign_rings(d)["13"] == "host" and EV.assign_rings(d).drop("13").isin(EV.RING_ORDER[1:]).all()


def test_strict_reading_leaves_an_outside_venue_without_host(world):
    row = world["inst"].query("key == 'mwc'").iloc[0]
    d = EV.venue_distances(world["geo"], row["lat"], row["lon"], nearest_host=False)
    assert not d["host"].any() and d["dist_km"].min() > 0


def test_host_ring_and_zero_distance(world):
    d = EV.venue_distances(world["geo"], 41.4100, 2.2200)
    assert d.loc["69", "host"] and d.loc["69", "dist_km"] == 0 and d["host"].sum() == 1
    assert EV.assign_rings(d)["69"] == "host"


def test_reference_days_stay_inside_the_events_own_season(world):
    cat, ev = world["cat"], world["inst"].query("key == 'festa_gracia'").iloc[0]
    c2 = EV.event_catalogue(cat, ev)
    ref = c2[c2["ordinary"] & c2["day"].between(ev["start"] - pd.Timedelta(days=35), ev["end"] + pd.Timedelta(days=35))]
    assert len(ref) > 10 and (ref["month"].isin([7, 8])).all()           # other summer days only
    assert not ref["day"].between(ev["start"], ev["end"]).any()


def test_placebo_windows_match_length_weekday_and_are_ordinary(world):
    cat, ev = world["cat"], world["inst"].query("key == 'primavera'").iloc[0]
    c2 = EV.event_catalogue(cat, ev)
    pl = EV.placebo_windows(c2, ev, 10, np.random.default_rng(0))
    assert len(pl) == 10
    assert ((pl["end"] - pl["start"]).dt.days + 1 == ev["n_days"]).all()
    assert (pl["start"].dt.dayofweek == ev["start"].dayofweek).all()
    ok = c2.set_index("day")["ordinary"]
    assert all(ok.reindex(pd.date_range(s, e)).all() for s, e in zip(pl["start"], pl["end"]))
    assert (pl["start"] - ev["start"]).abs().dt.days.min() > ev["n_days"]


@pytest.fixture(scope="module")
def result(world):
    w = world
    return {bm: EV.run_events(w["b"], w["c"], w["cat"], w["inst"], w["geo"], w["elig"], dict(CFG, benchmark=bm))
            for bm in ("city", "remote")}


@pytest.mark.parametrize("bm", ["city", "remote"])
def test_planted_host_effects_are_found_and_the_null_event_is_not(result, bm):
    s = result[bm]["summary"].set_index("key")
    assert s.loc["primavera", "host_p_value"] <= 0.10 and s.loc["primavera", "host_excess"] > 0.3
    assert s.loc["festa_gracia", "host_p_value"] <= 0.10 and s.loc["festa_gracia", "host_excess"] > 0.3
    assert s.loc["sonar", "host_excess"] < 0.15                      # negative control: nothing planted


def test_effect_falls_with_distance_around_a_planted_event(result):
    r = result["remote"]["rings"].query("window == 'primavera_2024'").set_index("ring")["excess"]
    assert r["host"] > r["near (<=1 km)"] > r["mid (1-2.5 km)"] > r["far (2.5-5 km)"] - 1e-9
    assert abs(r["remote (>5 km)"]) < 1e-9                           # benchmark ring is zero by construction


def test_decay_fit_recovers_the_planted_length_and_sees_nothing_in_the_control(result):
    d = result["remote"]["decay"].set_index("window")
    assert 1.0 <= d.loc["festa_gracia_2024", "lambda_km"] <= 2.0 and d.loc["festa_gracia_2024", "r2"] > 0.5
    assert 1.0 <= d.loc["primavera_2024", "lambda_km"] <= 3.0
    assert d.loc["sonar_2024", "r2"] < 0.1


def test_event_outside_the_city_still_gets_a_distance_profile(result):
    r = result["remote"]["rings"].query("window == 'mwc_2024'")
    assert "host" in set(r["ring"]) and r["excess"].max() > 0.03   # host = gateway barri 13; barri 12 (<=1 km) is under 5,000 residents


def test_outputs_carry_no_counts(result):
    for t in result["city"].values():
        assert not any(k in c.lower() for c in t.columns for k in ("visitors", "trips", "count", "level", "population"))


def test_flows_into_the_host_rise_on_event_days(world):
    ev = world["inst"].query("key == 'primavera'").iloc[0]
    dist = EV.venue_distances(world["geo"], ev["lat"], ev["lon"])
    f = EV.flow_effects(world["od"], world["cat"], ev, dist, CFG)
    assert not f.empty
    to = f[f["direction"] == "to_host"]
    assert abs(to["median_uplift_log"].median() - np.log(2.0)) < 0.25        # planted x (1 + A) = x2 into the host
    assert abs(to["share_of_extra_trips"].sum() - 1) < 1e-6
    mwc = world["inst"].query("key == 'mwc'").iloc[0]
    assert not EV.flow_effects(world["od"], world["cat"], mwc, dist, CFG).empty       # outside venue: flows via gateway barri 13
    strict = mwc.copy()
    strict["host"] = None
    assert EV.flow_effects(world["od"], world["cat"], strict, dist, CFG).empty                     # no host, no flows


def test_recurring_event_pattern_is_repeatable_and_the_control_is_not(world):
    w = world
    pr = PR.load_config("periods_config.json")
    inst = EV.event_instances(w["cal"], w["reg"], w["geo"])
    inst = inst[inst["key"].isin(["primavera", "sonar"])]
    R = EV.run_events(w["b"], w["c"], w["cat"], inst, w["geo"], w["elig"], dict(CFG, benchmark="remote"))
    rp = EV.repeatability(R["units"], R["summary"]).set_index("key")["spearman_excess"]
    assert rp["primavera"].mean() > 0.4 if hasattr(rp["primavera"], "mean") else rp["primavera"] > 0.4
    assert abs(np.mean(rp["sonar"])) < 0.3


def test_every_register_venue_has_a_host_and_a_reason():
    """Data check on the team's register (data/public/event_register.csv): the venue rule gives every venue a host,
    and any venue a polygon does not contain is either a city-edge artefact (< 100 m) or a venue outside Barcelona."""
    geo = EV.load_geometry("data/public/barris.geojson")
    reg = EV.load_register("data/public/event_register.csv")
    for _, r in reg.iterrows():
        d = EV.venue_distances(geo, r["lat"], r["lon"])
        assert d["host"].sum() == 1, r["key"]
    pv = EV.venue_distances(geo, *reg.set_index("key").loc["primavera", ["lat", "lon"]])
    gv = EV.venue_distances(geo, *reg.set_index("key").loc["mwc", ["lat", "lon"]])
    assert pv.index[pv["host"]][0] == "70" and pv.loc["70", "dist_km"] < EV.EDGE_TOLERANCE_KM
    assert gv.index[gv["host"]][0] == "13" and gv.loc["13", "dist_km"] > EV.EDGE_TOLERANCE_KM


# ------------------------------------------------------------------ run_events.py (product footprints)
def test_run_events_finds_the_planted_events_and_not_the_control():
    import subprocess, sys
    r = subprocess.run([sys.executable, "run_events.py", "--mode", "synthetic", "--no-sensitivity"], cwd=ROOT,
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads((ROOT / "outputs" / "synthetic" / "events_product" / "events.json").read_text())
    E = j["events"]
    for k in ("primavera", "festa_gracia", "mwc"):           # planted in make_synthetic_events.PLANTS
        assert E[k]["verdict"] == "caused", k
    assert E["sonar"]["verdict"] != "caused"                 # negative control
    for k in ("primavera", "festa_gracia", "mwc"):           # the second test keeps what the first proved
        assert E[k]["second"]["verdict"] == "supported", k
    assert E["sonar"]["second"]["verdict"] != "supported"   # and still rejects the control
    assert E["sonar"]["footprint"] == {}
    # primavera's footprint is near the venue: every footprint barri closer than 5 km
    geo = EV.load_geometry(ROOT / "data" / "public" / "barris.geojson")
    reg = EV.load_register(ROOT / "data" / "public" / "event_register.csv").set_index("key")
    d = EV.venue_distances(geo, reg.loc["primavera", "lat"], reg.loc["primavera", "lon"])
    assert len(E["primavera"]["footprint"]) >= 3
    assert all(d.loc[b, "dist_km"] < 5 for b in E["primavera"]["footprint"])
    for k, v in E.items():
        for c in ("visitors", "count", "trips"):
            assert c not in json.dumps(v)


def test_holidays_are_trimmed_off_event_windows():
    import run_events as RE
    cal = PR.load_calendar(ROOT / "data" / "public" / "calendar_bcn_2023_2025.csv")
    geo = EV.load_geometry(ROOT / "data" / "public" / "barris.geojson")
    reg = EV.load_register(ROOT / "data" / "public" / "event_register.csv")
    inst = RE.trim_holidays(EV.event_instances(cal, reg, geo), cal).set_index("window")
    assert inst.loc["sant_joan_2024", "start"] == inst.loc["sant_joan_2024", "end"] == pd.Timestamp("2024-06-23")
    assert inst.loc["festa_gracia_2024", "start"] == pd.Timestamp("2024-08-16")
    assert inst.loc["primavera_2024", "trimmed"] == False
