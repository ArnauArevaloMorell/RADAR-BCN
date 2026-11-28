# Sealed forecasts

Each block below is the SHA-256 fingerprint of a forecast file made by `python run_forecast.py --seal` from the
Telefónica data available at that time. The forecasts themselves are derived from confidential data and are not in
this repository; the fingerprint proves they have not changed since the date shown.

To check a seal: check out the code commit it names, put the same Telefónica files in `data/telefonica/`, run
`python run_forecast.py`, and compare the sha256 it prints with the one below. To score the forecasts, compare each
barri's `forecast_pct` with its actual uplift in the window, computed the same way (`forecast.py`).
