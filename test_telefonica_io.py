"""Tests for the streaming reader/aggregator. Everything uses FAKE files from fixture.py. Run: pytest -q"""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

import codes as C
import fixture as F
import telefonica_io as T

POP = pd.read_csv("data/public/Padro_population_by_neighbourhood_2023_2025.csv", dtype={"neighbourhood_code": str})
OFFICIAL = POP[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
DF = F.daily_fixture(POP, seed=3)


def run(path, **kw):
    members = [m for m in T.list_members(path) if m.opener is not None]
    return T.aggregate_mobility(members[0], log=lambda s: None, **kw)


def as_truth_frame(res: T.MobilityAgg) -> pd.DataFrame:
    table, cmap = T.finalise_mobility(res, OFFICIAL, log=lambda s: None)
    table = table.assign(ym=table["month"].dt.strftime("%Y-%m"), o_off=table["origin"].astype(int),
                         d_off=table["dest"].astype(int)).rename(columns={"segment": "origen"})
    return table[["ym", "origen", "o_off", "d_off", "viajes", "n_rows", "n_pos"]]


def same(a, b):
    key = ["ym", "origen", "o_off", "d_off"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[key + ["viajes", "n_rows", "n_pos"]].astype({"viajes": float, "n_rows": "int64", "n_pos": "int64"}),
                                  b[key + ["viajes", "n_rows", "n_pos"]].astype({"viajes": float, "n_rows": "int64", "n_pos": "int64"}),
                                  check_dtype=False)


def test_aggregate_reproduces_ground_truth(tmp_path):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p)
    same(as_truth_frame(run(p)), F.truth(DF))


def test_chunking_does_not_change_the_result(tmp_path):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p)
    same(as_truth_frame(run(p, chunksize=7_001)), as_truth_frame(run(p, chunksize=10_000_000)))


@pytest.mark.parametrize("sep,enc", [(";", "utf-8"), ("\t", "latin-1"), (",", "utf-8")])
def test_delimiter_and_encoding_are_detected(tmp_path, sep, enc):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p, sep=sep, encoding=enc)
    res = run(p)
    assert res.stats["sep"] == sep
    same(as_truth_frame(res), F.truth(DF))          # accents in 'Gràcia', 'Sants - Badal' etc. survive both encodings


@pytest.mark.parametrize("fmt", ["iso", "compact", "dmy"])
def test_day_formats(tmp_path, fmt):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p, day_fmt=fmt)
    res = run(p)
    assert res.stats["day_format"] == fmt
    same(as_truth_frame(res), F.truth(DF))


def test_unknown_day_format_is_refused_not_guessed(tmp_path):
    bad = DF.assign(day=pd.to_datetime(DF["day"]))
    p = tmp_path / "m.zip"
    F.write_zip(bad, p)
    # rewrite the zip with a format the detector does not know (31.01.2024)
    df = pd.read_csv(io.BytesIO(zipfile.ZipFile(p).read("movilidad_barrios.csv")), dtype=str)
    df["day"] = pd.to_datetime(df["day"]).dt.strftime("%d.%m.%Y")
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("movilidad_barrios.csv", df.to_csv(index=False))
    with pytest.raises(ValueError, match="--date-format"):
        run(p)
    same(as_truth_frame(run(p, date_format="%d.%m.%Y")), F.truth(DF))


def test_8_and_9_digit_codes_are_the_same_barri(tmp_path):
    mixed = DF.copy()
    flip = np.random.default_rng(0).random(len(mixed)) < 0.5
    mixed.loc[flip, "barrio_origen"] = mixed.loc[flip, "o_off"].map(lambda n: F.raw_code(n, digits=9))
    mixed.loc[~flip, "barrio_destino"] = mixed.loc[~flip, "d_off"].map(lambda n: F.raw_code(n, digits=9))
    p = tmp_path / "m.zip"
    F.write_zip(mixed, p)
    same(as_truth_frame(run(p)), F.truth(DF))


def test_rows_without_a_barrio_at_both_ends_are_dropped_and_counted(tmp_path):
    # M3-style rows: the municipality side has '-' for the barrio
    m3 = DF.head(500).copy()
    m3["barrio_destino"] = "-"
    m3["barrio_destino_name"] = "-"
    m3["municipio_destino"] = "08245"
    p = tmp_path / "m.zip"
    F.write_zip(pd.concat([DF, m3], ignore_index=True), p)
    res = run(p)
    assert res.stats["rows_not_barrio_to_barrio"] == 500
    same(as_truth_frame(res), F.truth(DF))


def test_bad_dates_and_bad_numbers_are_counted(tmp_path):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p)
    df = pd.read_csv(io.BytesIO(zipfile.ZipFile(p).read("movilidad_barrios.csv")), dtype=str, keep_default_na=False)
    df.loc[[5, 6, 7], "day"] = ["2024-13-45", "", "2024-02-30"]       # impossible months are NOT valid dates
    df.loc[[10, 11], "viajes"] = ["NA", "abc"]
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("movilidad_barrios.csv", df.to_csv(index=False))
    res = run(p)
    assert res.stats["rows_bad_date"] >= 2                              # 2024-02-30 has a valid year-month, so only 2 are certain
    assert res.stats["viajes_unparsable"] == 2


def test_unknown_barrio_codes_are_dropped_and_reported(tmp_path):
    odd = DF.copy()
    idx = odd.index[:300]
    odd.loc[idx, "barrio_origen"] = "80199999"                          # district 99 does not exist
    p = tmp_path / "m.zip"
    F.write_zip(odd, p)
    res = run(p)
    # such rows have no valid code: normalise_code accepts it as 9-digit text, decode rejects it at finalise time
    table, cmap = T.finalise_mobility(res, OFFICIAL, log=lambda s: None)
    assert "080199999" in cmap.unresolved_codes
    assert res.stats["rows_dropped_unmapped_code"] > 0
    assert len(table) > 0 and table["origin"].isin(C.OFFICIAL_CODES).all()


def test_both_readings_of_the_codes_are_recovered_from_names(tmp_path):
    for scheme in C.SCHEMES:
        df = F.daily_fixture(POP, seed=1, scheme=scheme, days_per_month=2)
        p = tmp_path / f"{scheme}.zip"
        F.write_zip(df, p)
        res = run(p)
        table, cmap = T.finalise_mobility(res, OFFICIAL, log=lambda s: None)
        assert cmap.scheme == scheme and cmap.coverage == 1.0
        same(as_truth_frame(res), F.truth(df))


def test_zero_rows_may_be_absent_from_the_file(tmp_path):
    df = F.daily_fixture(POP, seed=4, drop_zero_rows=True)
    p = tmp_path / "m.zip"
    F.write_zip(df, p)
    res = run(p)
    same(as_truth_frame(res), F.truth(df))
    assert res.stats["rows_zero"] == 0


def test_day_coverage_is_reported(tmp_path):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p)
    res = run(p)
    assert dict(zip(res.days["ym"], res.days["n_days"])) == {"2024-01": 4, "2024-02": 4, "2024-03": 4}


def test_loader_keeps_visitor_segments_only_by_default(tmp_path):
    table, _ = T.finalise_mobility(run(_zip(tmp_path)), OFFICIAL, log=lambda s: None)
    path = tmp_path / "monthly.csv"
    table.to_csv(path, index=False)
    vis = T.load_monthly_aggregate(path)                                  # default: Internacional + Nacional + Regional
    allseg = T.load_monthly_aggregate(path, segments=T.SEGMENTS_ALL)
    res_only = T.load_monthly_aggregate(path, segments=("Residente",))
    assert vis["trips"].sum() + res_only["trips"].sum() == pytest.approx(allseg["trips"].sum())
    assert (vis["origin"] != vis["dest"]).all()
    with pytest.raises(ValueError, match="not in the file"):
        T.load_monthly_aggregate(path, segments=("Turista",))


def _zip(tmp_path):
    p = tmp_path / "m.zip"
    F.write_zip(DF, p)
    return p


def test_listing_handles_nested_zips_directories_and_unsupported_files(tmp_path):
    inner = tmp_path / "inner.zip"
    F.write_zip(DF.head(200), inner, member="deep.csv", extra={"skip.parquet": b"PAR1"})
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as zf:
        zf.write(inner, "output/inner.zip")
        zf.writestr("output/readme.txt", "a,b\n1,2\n")
        zf.writestr("__MACOSX/._junk", "x")
    names = {m.name: m for m in T.list_members(outer)}
    assert "output/inner.zip!/deep.csv" in names and "output/readme.txt" in names
    assert names["output/inner.zip!/skip.parquet"].opener is None          # listed, not readable
    assert not any("__MACOSX" in n for n in names)
    sn = T.sniff(names["output/inner.zip!/deep.csv"])
    assert "barrio_origen" in sn.norm
    assert T.classify(sn).startswith("M1")
    # a folder of loose files
    d = tmp_path / "folder"
    d.mkdir()
    (d / "a.csv").write_text("day;viajes\n2024-01-01;3\n")
    assert [m.name for m in T.list_members(d)] == ["a.csv"]


def test_classify_tourism_headers():
    def sn(cols):
        return T.Sniff("utf-8", ",", cols, {T.norm_col(c): c for c in cols})
    assert T.classify(sn(["año", "mes", "cod_municipio", "desc_municipio", "cod_barrio", "origen", "tipo_visitante", "visitantes"])).startswith("T4")
    assert T.classify(sn(["año", "mes", "Date_dt", "cod_municipio", "cod_barrio", "origen", "tipo_visitante", "visitantes"])).startswith("T5")
    assert T.classify(sn(["año", "mes", "cod_barrio", "pais_Residencia", "tipo_visitante", "visitantes"])).startswith("T8")
    assert T.classify(sn(["año", "mes", "cod_barrio", "origen", "genero", "edad", "nivel_renta", "visitantes"])).startswith("T9")
    assert T.classify(sn(["day", "origen", "municipio_origen", "municipio_destino", "viajes"])).startswith("M2")


def test_fixture_to_indicator_end_to_end(tmp_path):
    """Fake daily file in the real layout -> monthly aggregate -> spillover indicator, with visitor segments only."""
    import spillover as sp
    df = F.daily_fixture(POP, months=("2023-01", "2023-02", "2024-01", "2024-02"), days_per_month=3, seed=5)
    p = tmp_path / "m.zip"
    F.write_zip(df, p)
    table, _ = T.finalise_mobility(run(p), OFFICIAL, log=lambda s: None)
    out = tmp_path / "monthly.csv"
    table.to_csv(out, index=False)
    fm = T.load_monthly_aggregate(out)
    assert set(fm["origin"]) <= set(C.OFFICIAL_CODES) and fm["month"].nunique() == 4
    pop = sp.load_population("data/public/Padro_population_by_neighbourhood_2023_2025.csv")
    ref = pd.DatetimeIndex(["2023-01-01", "2023-02-01"])
    sat = sp.pick_saturated(fm, pop, ref, k=10)
    assert len(sat) == 10
    t = sp.add_yoy(sp.spillover_table(fm, pop, sat))
    s = sp.summarise(t, pd.DatetimeIndex(["2024-01-01", "2024-02-01"]), min_months=2)
    assert s["spillover_z"].notna().mean() >= 0.95          # Charter objective 4 on the fake file
    # visitors only: totals must be strictly below the all-segment totals
    assert fm["trips"].sum() < T.load_monthly_aggregate(out, segments=T.SEGMENTS_ALL)["trips"].sum()


# --------------------------------------------------------------------------- one file per month (the real layout)
import aggregate_mobility as AM
import profile_telefonica as PT


def _csv(g, path):
    out = g[F.M1_COLUMNS].copy()
    out["day"] = pd.to_datetime(out["day"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)


def _monthly_folder(tmp_path):
    """FAKE copy of the real layout: <root>/<YYYY-MM>/movilidad_barrios_<YYYY-MM>_origen.csv plus an M3-style file."""
    root = tmp_path / "output_limite_legal"
    for ym, g in DF.groupby(DF["day"].dt.strftime("%Y-%m")):
        (root / ym).mkdir(parents=True)
        _csv(g, root / ym / f"movilidad_barrios_{ym}_origen.csv")
        m3 = g.copy()
        m3["barrio_origen"], m3["barrio_origen_name"] = "-", "-"            # municipality side: no barrio
        _csv(m3, root / ym / f"movilidad_mun_barrios_{ym}_origen.csv")
    return root


def test_one_file_per_month_gives_the_same_result_as_one_big_file(tmp_path):
    root = _monthly_folder(tmp_path)
    members = AM.pick_members(T.list_members(root), None)
    assert [m.name.split("/")[-1] for m in members] == [f"movilidad_barrios_{ym}_origen.csv" for ym in ("2024-01", "2024-02", "2024-03")]
    merged = T.merge_mobility([T.aggregate_mobility(m, log=lambda s: None) for m in members])
    same(as_truth_frame(merged), F.truth(DF))
    assert merged.stats["n_files"] == 3


def test_member_text_selects_only_the_matching_files(tmp_path):
    root = _monthly_folder(tmp_path)
    assert len(AM.pick_members(T.list_members(root), "movilidad_barrios_")) == 3
    assert len(AM.pick_members(T.list_members(root), "2024-02")) == 2
    with pytest.raises(SystemExit):
        AM.pick_members(T.list_members(root), "no_such_file")


def test_a_day_present_in_two_files_counts_once(tmp_path):
    jan = DF[DF["day"].dt.strftime("%Y-%m") == "2024-01"]
    days = sorted(jan["day"].unique())
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(jan[jan["day"].isin(days[:3])], a)
    _csv(jan[jan["day"].isin(days[1:])], b)                                   # days 2 and 3 are in both files
    parts = [T.aggregate_mobility(T.list_members(p)[0], log=lambda s: None) for p in (a, b)]
    merged = T.merge_mobility(parts)
    assert merged.days.set_index("ym")["n_days"].to_dict() == {"2024-01": len(days)}


def test_merge_adds_the_counters_and_flags_differing_settings(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(DF[DF["day"].dt.strftime("%Y-%m") == "2024-01"], a)
    _csv(DF[DF["day"].dt.strftime("%Y-%m") == "2024-02"], b)
    pa, pb = [T.aggregate_mobility(T.list_members(p)[0], log=lambda s: None) for p in (a, b)]
    m = T.merge_mobility([pa, pb])
    assert m.stats["rows"] == pa.stats["rows"] + pb.stats["rows"]
    assert m.stats["rows_kept"] == pa.stats["rows_kept"] + pb.stats["rows_kept"]
    for seg, n in m.stats["segments"].items():
        assert n == pa.stats["segments"].get(seg, 0) + pb.stats["segments"].get(seg, 0)
    pb.stats["day_format"] = "%d/%m/%Y"
    assert "|" in T.merge_mobility([pa, pb]).stats["day_format"]               # a changed format is visible, not hidden
    assert T.merge_mobility([pa]) is pa


def test_profile_keeps_the_first_and_last_file_of_each_kind():
    mk = lambda n: T.Member(n, 1, lambda: io.BytesIO(b""))
    months = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
    files = [mk(f"{ym}/movilidad_barrios_{ym}_origen.csv") for ym in months] + [mk("diccionario.csv")]
    keep, kinds = PT.representative(files)
    assert [m.name for m in keep] == [f"{months[0]}/movilidad_barrios_{months[0]}_origen.csv",
                                      f"{months[-1]}/movilidad_barrios_{months[-1]}_origen.csv", "diccionario.csv"]
    assert sorted(kinds.values()) == [1, 24]
