"""Tests for run_decision.py: the choice follows the fixed criteria and order, and never looks at 2025."""
import json

import pytest

import run_decision as D

CRIT = json.loads(D.CRITERIA.read_text(encoding="utf-8"))


def res(c1=True, c2=True, c3=True, hits=0):
    return {"C1": c1, "C2": c2, "C3": c3, "signal_2025": [{"method": "new", "hits": hits}]}


def test_first_passing_definition_in_the_fixed_order_wins():
    r = {"all": res(), "no_regional": res(c1=False), "international": res(), "overnight": res()}
    assert D.choose(r, CRIT)[0] == "overnight"           # order: no_regional, overnight, international, all


def test_nothing_is_chosen_when_no_definition_passes():
    r = {d: res(c2=False) for d in CRIT["definitions"]}
    chosen, why = D.choose(r, CRIT)
    assert chosen is None and "mentor" in why


def test_the_2025_signal_never_changes_the_choice():
    a = {d: res(hits=0) for d in CRIT["definitions"]}
    b = {d: res(hits=10 if d == "all" else 0) for d in CRIT["definitions"]}
    assert D.choose(a, CRIT) == D.choose(b, CRIT)


def test_criteria_use_only_pre_2025_years():
    assert max(CRIT["selection_years"]) <= 2024


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    import subprocess, sys
    out = tmp_path_factory.mktemp("dec") / "periods_all"
    subprocess.run([sys.executable, str(D.ROOT / "run_periods.py"), "--mode", "synthetic", "--visitors", "all",
                    "--out", str(out)], cwd=D.ROOT, check=True, capture_output=True)
    return out


def test_evaluate_reads_a_real_output_folder_and_finds_the_planted_events(synthetic_run):
    r = D.evaluate(synthetic_run, CRIT)
    assert r["C2"] and all(v <= 5 for v in r["C2_windows"].values())
    assert all(int(k[-4:]) in CRIT["selection_years"] for k in list(r["C1_windows"]) + list(r["C2_windows"]))
