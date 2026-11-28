"""Tests for the critical-period approach (periods.py, run_periods.py, daily loaders). Synthetic data only."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import codes as C
import fixture as F
import periods as PR
import spillover as sp
import tourism as TM
from make_synthetic_daily import BEACH_BARRIS, CHRISTMAS_BARRIS, PEAK_RISERS, write_synthetic_daily

ROOT = Path(__file__).parent


@pytest.fixture(scope="module")
def pop():
    return sp.load_population(ROOT / "data/public/Padro_population_by_neighbourhood_2023_2025.csv")


@pytest.fixture(scope="module")
def cal():
    return PR.load_calendar(ROOT / "data/public/calendar_bcn_2023_2025.csv")


@pytest.fixture(scope="module")
def syn(pop, cal, tmp_path_factory):
    paths = write_synthetic_daily(tmp_path_factory.mktemp("daily"), pop, cal)
    cm = C.load_codemap(paths["codemap"])
    tb, tc = TM.load_barrio_day(paths["tourism_zip"], cm), TM.load_city_day(paths["tourism_zip"])
    b, c = PR.daily_panel(tb, tc, pop)
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    wins = PR.windows(cal)
    ws = PR.relative_to_city(PR.window_stats(b, cat, wins), PR.window_stats(c, cat, wins))
    return dict(paths=paths, tb=tb, tc=tc, b=b, c=c, cat=cat, wins=wins, ws=ws)


# --------------------------------------------------------------------------- calendar
def test_calendar_is_consistent(cal):
    assert set(cal["kind"]) == {"holiday", "period", "event"}
    easter = cal[cal["key"] == "easter"].set_index("year")
    assert easter.loc[2024, "start"] == pd.Timestamp("2024-03-24") and easter.loc[2025, "end"] == pd.Timestamp("2025-04-21")
    assert set(cal.loc[cal["scope"] != "city", "scope"]) <= set(C.OFFICIAL_CODES)


def test_day_catalogue_types(cal):
    cat = PR.day_catalogue(pd.date_range("2024-01-01", "2024-12-31"), cal)
    t = cat.set_index("day")
    assert t.loc["2024-03-29", "day_type"] == "holiday"                 # Good Friday
    assert t.loc["2024-03-27", "day_type"] == "critical period"         # Holy Week, Wednesday
    assert t.loc["2024-08-05", "period"] == "summer"
    assert t.loc["2024-02-27", "day_type"] == "event"                   # MWC
    assert t.loc["2024-10-15", "day_type"] == "ordinary weekday"
    assert t.loc["2024-10-19", "day_type"] == "ordinary weekend"
    assert len(cat) == 366


# --------------------------------------------------------------------------- window statistics
def test_uplift_is_weekday_matched(cal):
    """Weekends are 2x weekdays everywhere; a window doubles barri 01. Uplift must be log 2 for 01 and 0 for 02,
    whatever weekdays the window contains."""
    days = pd.date_range("2024-01-08", "2024-05-31")
    cat = PR.day_catalogue(days, cal)
    w = pd.DataFrame([{"key": "test", "year": 2024, "window": "test_2024", "scope": "city",
                       "start": pd.Timestamp("2024-02-09"), "end": pd.Timestamp("2024-02-12")}])   # Fri-Mon
    rows = []
    for d in days:
        base = 2.0 if d.dayofweek >= 5 else 1.0
        for u in ("01", "02"):
            m = 2.0 if (u == "01" and w["start"][0] <= d <= w["end"][0]) else 1.0
            rows.append({"day": d, "barrio": u, "pressure": base * m})
    ws = PR.window_stats(pd.DataFrame(rows), cat, w).set_index("unit")
    assert ws.loc["01", "uplift"] == pytest.approx(np.log(2))
    assert ws.loc["02", "uplift"] == pytest.approx(0.0)


def test_windows_outside_the_data_are_skipped(syn):
    assert "christmas_2023" not in set(syn["ws"]["window"])            # 22 Dec 2022 - 6 Jan 2023: mostly before the data
    assert {"easter_2023", "easter_2024", "easter_2025", "summer_2025"} <= set(syn["ws"]["window"])


def test_daily_loaders_read_t5_and_t2(syn):
    assert syn["tb"]["barrio"].nunique() == 73 and syn["tb"]["day"].nunique() == 974
    assert set(syn["tb"]["origen"]) == {"Internacional", "Nacional", "Regional"}
    assert syn["tc"]["day"].nunique() == 974


# --------------------------------------------------------------------------- what the approach must recover
def test_barri_scoped_events_stand_out(syn):
    s = PR.event_sanity(syn["ws"])
    planted = s[s["key"].isin(["primavera", "festa_gracia"])]                # the only events the generator plants
    assert len(planted) == 5 and (planted["rank_of_73"] == 1).all()


def test_catalogue_finds_the_planted_types_without_reading_2025(syn, pop):
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    wk = PR.weekend_stats(syn["b"], syn["cat"])
    cb = PR.barri_catalogue(syn["ws"], wk, syn["b"], syn["cat"], names, upto_year=2024)
    assert all(cb.loc[c, "type"].startswith("Christmas") for c in CHRISTMAS_BARRIS)
    assert sum(cb.loc[c, "type"].startswith("Summer") for c in BEACH_BARRIS if c != "03") >= 2
    assert cb.loc["70", "type"] == "event: Primavera Sound" and cb.loc["31", "type"] == "event: Festa de Gràcia"
    assert (cb["type"] == "no marked peak").sum() >= 40                 # most barris have no special driver
    ws2 = syn["ws"].copy()
    ws2.loc[ws2["year"] == 2025, "rel_uplift"] = 9.0                      # poison 2025
    b2 = syn["b"].copy()
    b2.loc[b2["day"] >= "2025-01-01", "pressure"] *= 50
    cb2 = PR.barri_catalogue(ws2, wk, b2, syn["cat"], names, upto_year=2024)
    pd.testing.assert_series_equal(cb["type"], cb2["type"])


def test_signal_check_recovers_the_peak_risers(syn):
    cy = PR.cross_year(syn["ws"])
    ann = PR.annual_growth(syn["b"], syn["cat"], syn["c"])
    allcy = pd.concat([cy, ann], ignore_index=True)
    elig = [c for c in C.OFFICIAL_CODES]
    sig = PR.signal_check(allcy, syn["ws"], ann, elig, PR.DEFAULT_CONFIG["signal_check"])
    assert sig["run"]
    new = sig["table"].iloc[0]
    assert new["method"].startswith("critical-window") and new["hits"] >= 4
    assert len(set(new["top"]) & set(PEAK_RISERS)) >= 4
    assert new["hits"] > sig["table"].iloc[1]["hits"]                     # beats the peak-level baseline


def test_dispersion_reports_persistence(syn):
    cy = PR.cross_year(syn["ws"])
    d = PR.dispersion(cy, list(C.OFFICIAL_CODES))
    assert {"iqr", "persistence_spearman"} <= set(d.columns)
    assert d.loc[(d["key"] == "summer") & (d["year"] == 2025), "persistence_spearman"].notna().all()


# --------------------------------------------------------------------------- flows
def test_flow_windows_shares_only(syn, pop):
    from aggregate_mobility_daily import load_daily_od
    od = load_daily_od(syn["paths"]["mobility_daily"])
    sat = PR.saturated_set(syn["b"], syn["cat"], pop, {"method": "top_k_pressure", "k": 10}, 2024)
    assert len(sat) == 10
    f = PR.flow_windows(od, syn["cat"], syn["wins"], sat)
    assert {"inbound_uplift", "sat_share_window", "sat_share_ref", "sat_share_change_pp"} <= set(f.columns)
    assert f["sat_share_window"].dropna().between(0, 1).all()
    assert "trips" not in f.columns


def test_daily_mobility_aggregator_matches_the_fixture(tmp_path, pop):
    from aggregate_mobility_daily import daily_from_member
    import telefonica_io as T
    df = F.daily_fixture(pop)
    F.write_zip(df, tmp_path / "m.zip")
    official = pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
    names = pd.concat([df[["barrio_origen", "barrio_origen_name"]].set_axis(["code", "name"], axis=1),
                       df[["barrio_destino", "barrio_destino_name"]].set_axis(["code", "name"], axis=1)]).drop_duplicates()
    cmap = C.build_code_map(names.assign(code=names["code"].map(C.normalise_code)), official)
    m = [x for x in T.list_members(tmp_path / "m.zip")][0]
    out = daily_from_member(m, cmap, log=lambda s: None)
    keep = (df["o_off"] != df["d_off"]) & (df["viajes"] > 0)
    want = df[keep].groupby(df["day"].dt.normalize())["viajes"].sum()
    got = out.set_index("day")[["Internacional", "Nacional", "Regional", "Residente"]].sum(axis=1).groupby(level=0).sum()
    pd.testing.assert_series_equal(got.sort_index().astype(float), want.sort_index().astype(float), check_names=False, check_freq=False, check_index_type=False)


# --------------------------------------------------------------------------- CLI
def test_cli_end_to_end_without_counts(tmp_path):
    out = tmp_path / "p"
    r = subprocess.run([sys.executable, "run_periods.py", "--mode", "synthetic", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((out / "summary.json").read_text())
    assert s["signal_check"]["run"] and sum(e["key"] in ("primavera", "festa_gracia") for e in s["event_sanity"]) == 5
    z = zipfile.ZipFile(out / "Team101C.CriticalPeriods.v0.1.zip")
    assert not any("_inputs" in n for n in z.namelist())
    for n in z.namelist():
        if n.endswith(".csv"):
            cols = set(pd.read_csv(z.open(n), nrows=1).columns)
            assert not cols & {"visitors", "trips", "viajes", "intl", "tourist", "trips_sat"}, (n, cols)


def test_visitor_filters(syn):
    tb = syn["tb"]
    assert len(PR.filter_visitors(tb, "all")) == len(tb)
    assert set(PR.filter_visitors(tb, "international")["origen"]) == {"Internacional"}
    assert "Regional" not in set(PR.filter_visitors(tb, "no_regional")["origen"])
    assert set(PR.filter_visitors(tb, "overnight")["tipo"]) == {"Turista"}
    with pytest.raises(ValueError):
        PR.filter_visitors(tb, "tourists")


def test_flows_ignore_tiny_destinations(syn, pop):
    from aggregate_mobility_daily import load_daily_od
    od = load_daily_od(syn["paths"]["mobility_daily"])
    sat = PR.saturated_set(syn["b"], syn["cat"], pop, {"method": "top_k_pressure", "k": 10}, 2024)
    lo = PR.flow_windows(od, syn["cat"], syn["wins"], sat, min_ref_daily_trips=0)
    hi = PR.flow_windows(od, syn["cat"], syn["wins"], sat, min_ref_daily_trips=1e9)
    assert len(lo) > 0 and len(hi) == 0
