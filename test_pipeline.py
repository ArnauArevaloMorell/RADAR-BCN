"""Tests for tourism loading, indicators 1.4.1-1.4.3, the index and the 2025 validation. FAKE data only. Run: pytest -q"""
import functools

import numpy as np
import pandas as pd
import pytest

import codes as C
import eti as E
import fixture as F
import indicators as I
import make_synthetic as S
import pipeline as P
import spillover as sp
import telefonica_io as T
import tourism as TM
import validation as V

POP = sp.load_population("data/public/Padro_population_by_neighbourhood_2023_2025.csv")
OFFICIAL = POP[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()


@functools.lru_cache(maxsize=1)
def world():
    d = S.make_synthetic_tourism(POP)
    fm = sp.monthly_flows(sp.standardise_flows(S.make_synthetic_flows(POP)))
    return d, fm


@functools.lru_cache(maxsize=1)
def cmap():
    mob = F.daily_fixture(POP, months=("2024-01",), days_per_month=1)
    names = mob[["barrio_origen", "barrio_origen_name"]].drop_duplicates().set_axis(["code", "name"], axis=1)
    return C.build_code_map(names, OFFICIAL)


def tz(tmp_path, t4=None, t1=None, **kw):
    d, _ = world()
    p = tmp_path / "t.zip"
    F.write_tourism_zip(d["T4"] if t4 is None else t4, d["T1"] if t1 is None else t1, p, **kw)
    return p


@functools.lru_cache(maxsize=1)
def full_run():
    import tempfile, pathlib
    d, fm = world()
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "t.zip"
        F.write_tourism_zip(d["T4"], d["T1"], p)
        tv, tc = TM.load_barrio_month(p, cmap()), TM.load_city_month(p)
    return tv, tc, fm, P.run(POP, tv, tc, fm)


# ------------------------------------------------------------------ loading
def test_loader_picks_t4_and_t1_not_the_distractor(tmp_path):
    p = tz(tmp_path)
    tv, tc = TM.load_barrio_month(p, cmap()), TM.load_city_month(p)
    assert set(tv["barrio"]) == set(C.OFFICIAL_CODES) and tv["month"].nunique() == 32
    assert set(tc.columns) == {"month", "origen", "tipo", "visitors"} and len(tc) == 32 * 5


@pytest.mark.parametrize("sep,enc", [(";", "utf-8"), ("\t", "latin-1")])
def test_tourism_delimiters_and_encodings(tmp_path, sep, enc):
    tv = TM.load_barrio_month(tz(tmp_path, sep=sep, encoding=enc), cmap())
    assert len(tv) == len(world()[0]["T4"])


def test_na_is_kept_as_missing_never_zero(tmp_path):
    t4 = world()[0]["T4"].copy()
    t4.loc[t4.index[:200], "visitantes"] = "NA"
    t4.loc[t4.index[200:210], "visitantes"] = ""
    tv = TM.load_barrio_month(tz(tmp_path, t4=t4), cmap())
    assert tv["visitors"].isna().sum() == 210 and (tv["visitors"] == 0).sum() == 0


def test_year_and_month_columns_both_readings():
    sn = T.Sniff("utf-8", ",", ["año", "mes"], {"ano": "año", "mes": "mes"})
    assert T.parse_yearmon(pd.DataFrame({"año": ["2024"], "mes": ["202403"]}), sn).tolist() == ["2024-03"]
    assert T.parse_yearmon(pd.DataFrame({"año": ["2024"], "mes": ["3"]}), sn).tolist() == ["2024-03"]
    with pytest.raises(ValueError):
        T.parse_yearmon(pd.DataFrame({"año": ["2024"], "mes": ["marzo"]}), sn)


def test_duplicate_rows_are_refused_because_summing_would_break_the_rule(tmp_path):
    t4 = world()[0]["T4"]
    with pytest.raises(ValueError, match="duplicated"):
        TM.load_barrio_month(tz(tmp_path, t4=pd.concat([t4, t4.head(5)])), cmap())


def test_unmappable_barrio_codes_stop_the_pipeline(tmp_path):
    t4 = world()[0]["T4"].assign(cod_barrio=lambda d: d["cod_barrio"].str.replace("08019", "08245"))
    with pytest.raises(RuntimeError, match="could be mapped"):
        TM.load_barrio_month(tz(tmp_path, t4=t4), cmap())


# ------------------------------------------------------------------ the unique-visitor rule
def test_city_total_comes_from_t1_not_from_adding_barris(tmp_path):
    tv, tc, _, _ = full_run()
    barri_sum = TM.segment_totals(tv, by="barrio").groupby("month")["visitors"].sum()
    city = TM.segment_totals(tc, by="city").set_index("month")["visitors"]
    assert (city < 0.8 * barri_sum).all()                 # same people visit several barris: sum overstates the city
    cp = I.city_pressure_table(tc, POP).set_index("month")
    assert cp["visitors"].equals(city) or np.allclose(cp["visitors"], city)


def test_segments_of_one_barri_and_month_are_added_and_na_makes_a_lower_bound():
    tv = pd.DataFrame({"month": pd.Timestamp("2024-01-01"), "barrio": "05",
                       "origen": ["Internacional", "Internacional", "Nacional", "Regional"],
                       "tipo": ["Turista", "Excursionista", "Turista", "Excursionista"],
                       "visitors": [100.0, 50.0, np.nan, 30.0]})
    t = TM.segment_totals(tv).iloc[0]
    assert t["visitors"] == 180 and t["intl"] == 150 and t["tourist"] == 100
    assert t["n_segments_ok"] == 3 and t["completeness"] == pytest.approx(0.6)


# ------------------------------------------------------------------ indicators on hand-made numbers
def toy(months=2, growth_a=1.2, growth_b=1.2, city_growth=1.2, comp_prev=1.0, comp_now=1.0):
    pop = pd.DataFrame({"neighbourhood_code": ["01", "02"] * 2, "year": [2023, 2023, 2024, 2024],
                        "resident_population": [10_000, 20_000, 10_000, 20_000], "neighbourhood_name": "x"})
    rows = []
    for m in range(1, months + 1):
        for y, f in ((2023, 1.0), (2024, None)):
            for b, base, g in (("01", 5000, growth_a), ("02", 8000, growth_b)):
                v = base * (1.0 if y == 2023 else g)
                rows.append({"month": pd.Timestamp(y, m, 1), "barrio": b, "visitors": v, "intl": v * 0.3,
                             "tourist": v * 0.5, "completeness": comp_prev if y == 2023 else comp_now})
    city = pd.DataFrame([{"month": pd.Timestamp(y, m, 1), "visitors": 20_000 * (1.0 if y == 2023 else city_growth),
                          "intl": 20_000 * 0.3 * (1.0 if y == 2023 else city_growth),
                          "tourist": 20_000 * 0.5 * (1.0 if y == 2023 else city_growth), "completeness": 1.0,
                          "population": 30_000.0} for m in range(1, months + 1) for y in (2023, 2024)])
    city["visitor_pressure"] = city["visitors"] / city["population"]
    vp = pd.DataFrame(rows)
    vp = I._pop_for(vp, pop, "barrio")
    vp["visitor_pressure"] = vp["visitors"] / vp["population"]
    return vp, city


def test_growth_uses_the_same_month_a_year_earlier_and_is_relative_to_the_city():
    vp, city = toy(growth_a=1.5, growth_b=1.2, city_growth=1.2)
    y = I.yoy_table(vp, city)
    a = y[(y["barrio"] == "01") & (y["month"] == "2024-02-01")].iloc[0]
    assert a["growth_log"] == pytest.approx(np.log(1.5))
    assert a["growth_rel_log"] == pytest.approx(np.log(1.5) - np.log(1.2))
    b = y[(y["barrio"] == "02") & (y["month"] == "2024-01-01")].iloc[0]
    assert b["growth_rel_log"] == pytest.approx(0.0)                    # grows exactly like the city
    assert y[y["month"].dt.year == 2023]["growth_log"].isna().all()      # nothing to compare 2023 with


def test_no_relative_growth_when_everyone_grows_alike():
    vp, city = toy(growth_a=1.3, growth_b=1.3, city_growth=1.3)
    ind = I.build_indicators(vp, city, pd.date_range("2024-01-01", periods=2, freq="MS"), min_pop=1, min_months=1)
    assert ind["growth_rel_log"].abs().max() < 1e-12 and ind["d_intl_rel_pp"].abs().max() < 1e-9


def test_low_completeness_months_are_not_compared():
    vp, city = toy(comp_prev=1.0, comp_now=0.4)                          # 2 of 5 segments survived this year
    y = I.yoy_table(vp, city)
    assert y["growth_rel_log"].isna().all() and y["d_intl_rel_pp"].isna().all()


def test_city_benchmark_falls_back_to_the_median_barri_and_says_so():
    vp, _ = toy(growth_a=1.5, growth_b=1.1)
    y = I.yoy_table(vp, None)
    assert (y["benchmark"] == "median barrio").all()
    two = y[y["month"] == "2024-01-01"]["growth_rel_log"]
    assert two.sum() == pytest.approx(0.0)                               # two barris around their own median


def test_small_populations_are_never_eligible():
    vp, city = toy()
    ind = I.build_indicators(vp, city, pd.date_range("2024-01-01", periods=2, freq="MS"), min_pop=15_000, min_months=1)
    assert ind["eligible_visitors"].to_dict() == {"01": False, "02": True}


# ------------------------------------------------------------------ index mechanics
def test_weights_select_and_renormalise_components():
    comp = pd.DataFrame({"pressure_z": [1.0, 2.0, np.nan], "growth_z": [3.0, np.nan, 1.0], "mix_z": [0.0, 0.0, 2.0],
                         "spillover_z": [2.0, 4.0, 3.0], "eligible_visitors": True, "is_saturated": False,
                         "visitor_pressure": 1.0}, index=["a", "b", "c"])
    eq = E.composite(comp)
    assert eq.loc["a", "eti"] == pytest.approx((1 + 3 + 0 + 2) / 4)
    assert eq.loc["b", "eti"] == pytest.approx((2 + 0 + 4) / 3)         # growth missing: mean of the other three
    only = E.composite(comp, {"pressure": 0, "growth": 1, "mix": 0, "spill": 0})
    assert only.loc[["a", "c"], "eti"].tolist() == [3.0, 1.0] and np.isnan(only.loc["b", "eti"])
    strict = E.composite(comp.assign(growth_z=np.nan, mix_z=np.nan), min_components=3)
    assert not strict["eti_eligible"].any()                             # only 2 components left everywhere


def test_two_rankings_differ_by_the_saturated_flag():
    comp = pd.DataFrame({"pressure_z": [3.0, 2.0, 1.0], "growth_z": [3.0, 2.0, 1.0], "mix_z": [3.0, 2.0, 1.0],
                         "spillover_z": [3.0, 2.0, 1.0], "eligible_visitors": True,
                         "is_saturated": [True, False, False], "visitor_pressure": [9.0, 2.0, 1.0]}, index=list("abc"))
    r = E.composite(comp)
    assert r["eti_rank_all"].tolist() == [1, 2, 3] and r["eti_emerging_rank"].tolist()[1:] == [1, 2]
    assert np.isnan(r.loc["a", "eti_emerging_rank"])


# ------------------------------------------------------------------ validation mechanics
def test_hit_rules_and_precision():
    g = pd.Series(np.arange(12, dtype=float) - 3, index=list("abcdefghijkl"))     # -3 .. 8
    assert V.hit_flags(g, "top_quartile").sum() == 3
    assert V.hit_flags(g, "top_tercile").sum() == 4
    assert V.hit_flags(g, "above_city").sum() == 8
    hits = V.hit_flags(g, "top_quartile")
    perfect = V.precision_at_k(g, hits, 3)
    assert perfect["hits"] == 3 and perfect["precision"] == 1.0 and perfect["hypergeom_p"] < 0.01
    worst = V.precision_at_k(-g, hits, 3)
    assert worst["hits"] == 0 and worst["hypergeom_p"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        V.hit_flags(g, "bogus")


# ------------------------------------------------------------------ the whole thing
def test_index_covers_at_least_95_percent_of_barris():
    *_, out = full_run()
    assert E.coverage(out["index"]) >= 0.95


def test_no_look_ahead_rewriting_2025_changes_nothing_in_the_index():
    tv, tc, fm, out = full_run()
    rng = np.random.default_rng(0)
    tv2, tc2, fm2 = tv.copy(), tc.copy(), fm.copy()
    for df, col in ((tv2, "visitors"), (tc2, "visitors"), (fm2, "trips")):
        df[col] = df[col].astype(float)
        late = df["month"] >= "2025-01-01"
        df.loc[late, col] = df.loc[late, col] * rng.uniform(0.2, 5.0, late.sum())
    out2 = P.run(POP, tv2, tc2, fm2)
    assert out2["saturated"] == out["saturated"]
    cols = ["pressure_z", "growth_z", "mix_z", "spillover_z", "eti", "eti_rank_all", "eti_emerging_rank"]
    pd.testing.assert_frame_equal(out["index"][cols], out2["index"][cols])
    assert not out["truth"]["growth_rel_log"].round(6).equals(out2["truth"]["growth_rel_log"].round(6))   # truth DID move


def test_saturated_set_needs_no_2025():
    tv, tc, fm, out = full_run()
    vp = out["visitor_pressure"]
    early = sp.pick_saturated(fm[fm["month"] < "2025-01-01"], POP, pd.date_range("2023-01-01", "2024-12-01", freq="MS"),
                              visitor_pressure=I.pressure_for_saturation(vp[vp["month"] < "2025-01-01"]))
    assert early == out["saturated"]


def test_synthetic_story_is_recovered_end_to_end():
    """Planted signal in, planted signal out: proves the code, NOT that spillover/mix/growth work in Barcelona."""
    *_, out = full_run()
    o = out["result"]["objectives"]
    assert len(set(o["emerging_top"]) & set(S.PLANTED_EMERGING)) >= 6
    assert o["objective_5_index_precision"] > o["objective_5_baseline_precision"]
    assert len(o["objective_2_hits_not_in_top10_pressure"]) >= 3
    assert len(o["objective_1_flagged_outside_ciutat_vella"]) >= 5
    assert out["sensitivity"]["index_beats_baseline"].all()


# ------------------------------------------------------------------ R2: weight check inside 2023-2024
def test_weight_check_never_reads_2025():
    tv, tc, fm, _ = full_run()
    a = P.run_weight_check(POP, tv, tc, fm)
    late = pd.Timestamp("2025-01-01")
    tv2, tc2, fm2 = tv.copy(), tc.copy(), fm.copy()
    tv2["visitors"], tc2["visitors"] = tv2["visitors"].astype(float), tc2["visitors"].astype(float)
    tv2.loc[tv2["month"] >= late, "visitors"] *= 9.5
    tc2.loc[tc2["month"] >= late, "visitors"] *= 0.3
    for c in fm2.columns:
        if c not in ("month", "origin", "dest") and pd.api.types.is_numeric_dtype(fm2[c]):
            fm2[c] = fm2[c].astype(float)
            fm2.loc[fm2["month"] >= late, c] *= 6.1
    b = P.run_weight_check(POP, tv2, tc2, fm2)
    pd.testing.assert_frame_equal(a["index"], b["index"])
    pd.testing.assert_frame_equal(a["result"]["table"], b["result"]["table"])
    assert a["saturated"] == b["saturated"]


def test_weight_check_reports_every_variant_and_the_baseline():
    t = full_run_check()["result"]["table"]
    assert set(t["method"]) >= set(E.VARIANTS) | {"baseline (current pressure)"}
    assert (t["k"] == 10).any() and t["precision"].between(0, 1).all()


@functools.lru_cache(maxsize=1)
def full_run_check():
    tv, tc, fm, _ = full_run()
    return P.run_weight_check(POP, tv, tc, fm)


# ------------------------------------------------------------------ one file per month (the real layout)
def _monthly_tourism_zip(tmp_path, sep=";"):
    """FAKE copy of the real layout: output_limite_legal/<YYYYMM>/<table>.csv for T4, T1 and look-alikes."""
    import io, zipfile
    d, _ = world()
    p = tmp_path / "turismo.zip"
    def month_of(df):
        return df["mes"].astype(str).str.slice(0, 6) if df["mes"].astype(str).str.fullmatch(r"\d{6}").all() else None
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        for ym, g4 in d["T4"].groupby(month_of(d["T4"])):
            g1 = d["T1"][month_of(d["T1"]) == ym]
            for name, g in (("visitantes_unicos_barrio_yearmon.csv", g4), ("visitantes_unicos_municipio_yearmon.csv", g1)):
                buf = io.BytesIO(); g.to_csv(buf, sep=sep, index=False); zf.writestr(f"output_limite_legal/{ym}/{name}", buf.getvalue())
            nights = pd.DataFrame({"año": 2024, "mes": ym, "semana": [1, 2], "periodo": ["2024-01-01", "2024-01-08"],
                                   "cod_municipio": "08019", "desc_municipio": "Barcelona", "origen": "Nacional",
                                   "pernoctaciones": [1, 2], "visitantes": [100, 90]})
            buf = io.BytesIO(); nights.to_csv(buf, sep=sep, index=False)
            zf.writestr(f"output_limite_legal/{ym}/pernoctaciones_semana.csv", buf.getvalue())
    return p


def test_one_tourism_file_per_month_gives_the_same_tables(tmp_path):
    d, _ = world()
    one = tz(tmp_path)
    many = _monthly_tourism_zip(tmp_path)
    key = ["month", "barrio", "origen", "tipo"]
    a, b = TM.load_barrio_month(one, cmap()), TM.load_barrio_month(many, cmap())
    pd.testing.assert_frame_equal(a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True))
    c, e = TM.load_city_month(one), TM.load_city_month(many)
    k1 = ["month", "origen", "tipo"]
    pd.testing.assert_frame_equal(c.sort_values(k1).reset_index(drop=True), e.sort_values(k1).reset_index(drop=True))
    assert b["month"].nunique() == 32


def test_overnight_stays_file_is_not_mistaken_for_t1():
    sn = T.Sniff("utf-8", ";", ["año", "mes", "semana", "periodo", "cod_municipio", "desc_municipio", "origen", "pernoctaciones", "visitantes"],
                 {T.norm_col(c): c for c in ["año", "mes", "semana", "periodo", "cod_municipio", "desc_municipio", "origen", "pernoctaciones", "visitantes"]})
    assert T.classify(sn).startswith("T3")


def test_na_in_the_day_column_does_not_hide_the_format():
    assert T.detect_day_format(["2023-01-01", "NA", "2023-01-02", ""]) == "iso"
