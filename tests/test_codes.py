"""Tests for the barrio-code matching (WBS 1.3.1 / risk R3). Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from shared import codes as C

POP = pd.read_csv("data/public/Padro_population_by_neighbourhood_2023_2025.csv",
                  dtype={"neighbourhood_code": str})
OFFICIAL = POP[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()


def raw_code(n: int, scheme: str) -> str:
    """Code Telefonica would use for official barri n under each reading (9-digit form)."""
    dd = C.district_of(n)
    tail = n - C.DISTRICT_OFFSET[dd - 1] if scheme == "district_seq" else n
    return f"08019{dd:02d}{tail:02d}"


def observed(scheme: str, as_int: bool = True, mangle_names: bool = False) -> pd.DataFrame:
    rows = []
    for _, r in OFFICIAL.iterrows():
        c = raw_code(int(r["neighbourhood_code"]), scheme)
        name = r["neighbourhood_name"]
        if mangle_names:                       # case, accents, hyphen spacing, articles all differ
            name = name.upper().replace(" - ", "-").replace("à", "a").replace("é", "e")
        rows.append({"code": int(c) if as_int else c, "name": name})   # int drops the leading zero -> 8 digits
    return pd.DataFrame(rows)


def test_district_structure_adds_up():
    assert sum(C.DISTRICT_SIZES) == 73
    assert [C.district_of(n) for n in (1, 4, 5, 10, 11, 18, 19, 21, 22, 27, 28, 32, 33, 43, 44, 56, 57, 63, 64, 73)] == \
           [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10]
    with pytest.raises(ValueError):
        C.district_of(74)


def test_normalise_code_eight_vs_nine_digits():
    assert C.normalise_code(80190101) == C.normalise_code("80190101") == C.normalise_code("080190101") == "080190101"
    assert C.normalise_code(80190101.0) == C.normalise_code("80190101.0") == "080190101"
    assert C.normalise_code(7) == "07"
    for bad in ("-", "", None, np.nan, "NA", "08019", "abc", "1234567"):
        assert C.normalise_code(bad) is None


def test_pdf_examples_decode_under_both_readings():
    # el Raval = 80190101 and la Barceloneta = 80190103 are the two examples printed in the data dictionary
    for s in C.SCHEMES:
        assert C.decode_barrio(C.normalise_code(80190101), s) == "01"
        assert C.decode_barrio(C.normalise_code(80190103), s) == "03"


def test_readings_diverge_outside_ciutat_vella():
    assert C.decode_barrio("080190201", "district_seq") == "05"        # Fort Pienc = 1st barri of the Eixample
    assert C.decode_barrio("080190205", "district_seq") == "09"        # ...but 5th in the Eixample is no. 9
    assert C.decode_barrio("080190205", "last2_official") == "05"
    assert C.decode_barrio("080190201", "last2_official") is None      # barri 1 is not in district 2
    assert C.decode_barrio("080191005", "district_seq") == "68"        # el Poblenou
    assert C.decode_barrio("080191068", "last2_official") == "68"
    assert C.decode_barrio("080010101", "district_seq") is None        # another municipality
    assert C.decode_barrio("080190999", "district_seq") is None        # district 9 has only 7 barris


@pytest.mark.parametrize("scheme", C.SCHEMES)
@pytest.mark.parametrize("as_int", [True, False])
def test_name_match_identifies_the_reading(scheme, as_int):
    cm = C.build_code_map(observed(scheme, as_int=as_int), OFFICIAL)
    assert cm.scheme == scheme
    assert cm.agreement[scheme] == 1.0
    assert cm.coverage == 1.0 and len(cm.mapping) == 73
    assert not cm.unresolved_codes and not cm.missing_official and not cm.warnings
    for n in range(1, 74):                 # every barri maps back to itself
        assert cm.mapping[raw_code(n, scheme)] == f"{n:02d}"
    C.sanity_check(cm)


def test_names_are_matched_loosely():
    cm = C.build_code_map(observed("district_seq", mangle_names=True), OFFICIAL)
    assert cm.scheme == "district_seq" and cm.coverage == 1.0 and not cm.unmatched_names


def test_garbled_names_still_resolve_through_the_winning_reading():
    obs = observed("district_seq")
    obs.loc[[10, 40, 70], "name"] = ["???", "Barri desconegut", "x"]
    cm = C.build_code_map(obs, OFFICIAL)
    assert cm.scheme == "district_seq" and cm.coverage == 1.0
    assert sorted(cm.unmatched_names) == ["???", "Barri desconegut", "x"]
    assert cm.mapping[raw_code(11, "district_seq")] == "11"


def test_wrong_names_are_not_silently_accepted():
    obs = observed("district_seq")
    obs["name"] = obs["name"].sample(frac=1, random_state=1).to_numpy()   # names no longer belong to their codes
    cm = C.build_code_map(obs, OFFICIAL)
    assert cm.scheme is None                              # neither reading explains the names
    assert any("no digit reading" in w for w in cm.warnings)


def test_no_usable_names_leaves_everything_unresolved_and_sanity_check_fails():
    obs = observed("district_seq")
    obs["name"] = "unknown"
    cm = C.build_code_map(obs, OFFICIAL)
    assert cm.scheme is None and cm.coverage == 0 and len(cm.unresolved_codes) == 73
    with pytest.raises(RuntimeError, match="covers only 0%"):
        C.sanity_check(cm)


def test_apply_handles_mixed_raw_values():
    cm = C.build_code_map(observed("district_seq"), OFFICIAL)
    raw = pd.Series([80190101, "80190103", "080191005", "-", "080010101", np.nan])
    out = cm.apply(raw)
    assert out.iloc[:3].tolist() == ["01", "03", "68"]
    assert out.iloc[3:].isna().all()


def test_tourism_codes_reuse_the_mobility_map_in_nine_digit_form():
    cm = C.build_code_map(observed("district_seq"), OFFICIAL)
    # same barri written 8-digit in mobility and 9-digit in tourism must land on the same official code
    assert cm.apply(pd.Series([80191005])).iloc[0] == cm.apply(pd.Series(["080191005"])).iloc[0] == "68"
