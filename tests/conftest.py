"""Lets the tests import the project folders (shared, forecast, events, ...) whichever way pytest is started."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
