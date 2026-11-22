# Event impact (new approach, 22/11) - code pack addition v0.7-draft

Question: how much does one dated event raise visitors per resident in the barri that hosts it, and how far does that reach into other barris?

| File | What |
|---|---|
| `events.py` | venue -> host barri and distance rings (numpy only), per-event effect vs weekday-matched reference days of the same season, placebo windows, rings, decay fit, repeatability, daily flows |
| `data/public/event_register.csv` | NEW input: one venue per calendar key (lat, lon, setting, attendance_per_day, source, check). Coordinates are approximate and marked `verify` |
| `make_synthetic_events.py` | FAKE data with planted host effect and spatial decay (Primavera, Festa de Gracia, MWC) and a negative control (Sonar) |
| `test_events.py` | 13 tests (run `python -m pytest -q test_events.py`, ~15 s) |
| `build_notebook_07.py` -> `07_event_impact.ipynb` | notebook, `MODE = "synthetic"` or `"real"`; outputs in `outputs/<mode>/events/` |

Add an event: one row in `calendar_bcn_2023_2025.csv` (kind `event`, scope = barri code or `city`) plus one row for its key in `event_register.csv`.
Real run: same inputs as `run_periods.py` (tourism zip, code map; the daily mobility file is optional and only feeds the flows section).
No counts are printed or saved (risk R10).
