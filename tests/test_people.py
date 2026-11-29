"""Tests for people/model.py and people/run.py (FAKE data only)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from people import model as PE

ROOT = Path(__file__).resolve().parents[1]
POP = pd.DataFrame({"neighbourhood_code": ["01", "02"], "neighbourhood_name": ["a", "b"], "year": 2025,
                    "resident_population": [10_000, 20_000]})


def test_trips_into_a_barri_leave_out_trips_inside_it_and_split_residents_from_visitors():
    od = pd.DataFrame({"day": ["2025-01-01"] * 3, "origin": ["01", "02", "02"], "dest": ["02", "02", "01"],
                       "Internacional": [10, 99, 5], "Nacional": [0, 0, 5], "Regional": [0, 0, 0], "Residente": [30, 99, 20]})
    P = PE.trip_panels(od, POP)
    r = P["residents"][0].set_index("barrio")["pressure"]
    v = P["visitors"][0].set_index("barrio")["pressure"]
    assert np.isclose(r["02"], 30 / 20_000) and np.isclose(r["01"], 20 / 10_000)      # the 02 -> 02 row is left out
    assert np.isclose(v["01"], 10 / 10_000)
    assert np.isclose(P["everyone"][0].set_index("barrio")["pressure"]["02"], 40 / 20_000)


def test_displacement_rule():
    T = pd.DataFrame({"barri": ["01", "01", "02", "02"], "group": ["tourists", "residents"] * 2,
                      "rel_change": [np.log(1.2), np.log(0.85), np.log(1.2), np.log(0.95)]})
    d = PE.displacement(T)
    assert list(d["barri"]) == ["01"]


def test_runner_finds_the_planted_sant_joan_residents_at_the_beach():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "people.run", "--mode", "synthetic"], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads((ROOT / "outputs" / "synthetic" / "people" / "people.json").read_text())
    sj = j["events"]["residents"]["sant_joan"]
    assert sj["verdict"] == "proven" and {"03", "67", "68"} <= set(sj["fills"])          # the planted beach crowd
    assert list(sj["fills"])[:3] == sorted(list(sj["fills"])[:3], key=lambda b: -sj["fills"][b])
    assert j["events"]["residents"]["sonar"]["verdict"] != "proven"
    assert "SYNTHETIC" in (ROOT / "outputs" / "synthetic" / "people" / "PEOPLE_SHEET.md").read_text()
    vals = [v for row in j["trends"].values() for v in row.values()]
    assert vals and all(abs(v) < 1000 for v in vals)          # percentages, never counts
