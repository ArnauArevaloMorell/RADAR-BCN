"""Risk R10: nothing derived from the Telefonica data may be committed. These checks run on the files git tracks."""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tracked(*patterns):
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", *patterns], cwd=ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / p for p in out.stdout.decode().split("\0") if p]


# Traces a run on the real files leaves in a notebook's saved output
REAL_RUN = re.compile(r"outputs[\\/]+real|data[\\/]+telefonica|[A-Za-z]:\\\\|C:\\Users|/Users/|/home/(?!user/RADAR)")


def test_no_committed_notebook_carries_output_of_a_real_run():
    bad = []
    for nb in _tracked("*.ipynb"):
        cells = json.loads(nb.read_text(encoding="utf-8")).get("cells", [])
        text = json.dumps([c.get("outputs", []) for c in cells if c.get("cell_type") == "code"])
        if REAL_RUN.search(text):
            bad.append(nb.name)
    assert not bad, (f"{bad}: saved output points at real data or a personal machine. Clear the outputs "
                     "(Kernel > Restart & Clear Output, or `jupyter nbconvert --clear-output --inplace`) before committing.")


def test_only_synthetic_outputs_are_tracked():
    bad = [str(p.relative_to(ROOT)) for p in _tracked("outputs") if not str(p.relative_to(ROOT)).startswith("outputs/synthetic/")]
    assert not bad, f"tracked files outside outputs/synthetic/: {bad}"
