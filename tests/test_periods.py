"""Tests for the critical-period approach (shared/periods.py, run_periods.py, daily loaders). Synthetic data only."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shared import codes as C
from synthetic import fixture as F
from shared import periods as PR
from shared import barris as sp
from shared import tourism as TM
from synthetic.daily_data import write_synthetic_daily

ROOT = Path(__file__).resolve().parents[1]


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


# --------------------------------------------------------------------------- flows


def test_daily_mobility_aggregator_matches_the_fixture(tmp_path, pop):
    from data_prep.aggregate_mobility_daily import daily_from_member
    from shared import telefonica_io as T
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


def test_visitor_filters(syn):
    tb = syn["tb"]
    assert len(PR.filter_visitors(tb, "all")) == len(tb)
    assert set(PR.filter_visitors(tb, "international")["origen"]) == {"Internacional"}
    assert "Regional" not in set(PR.filter_visitors(tb, "no_regional")["origen"])
    assert set(PR.filter_visitors(tb, "overnight")["tipo"]) == {"Turista"}
    with pytest.raises(ValueError):
        PR.filter_visitors(tb, "tourists")


