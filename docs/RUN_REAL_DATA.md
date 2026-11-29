# Run on the real Telefónica data

Everything runs on your laptop. Nothing confidential leaves it, and nothing in `data/telefonica/` or `outputs/real/`
can be committed (`.gitignore` and `test_confidentiality.py`). Every summary sheet holds percentages, ranks and
correlations only; it is still derived from confidential data, so share it only as agreed (risk R10).

## Setup (once)

```
git pull
python3 -m venv .venv                 # only if there is no working .venv
source .venv/bin/activate
python -m pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest
```

Data in `data/telefonica/`: the tourism zip (`output_limite_legal_turismo_v2.zip`) and the code map
(`mobility_monthly_od_codemap.csv`, made by `python -m data_prep.aggregate_mobility PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv`).

## 0 · Everything in one command

```
git pull
python -m pipeline
open outputs/real/dashboard/RADAR-BCN.html
```

About ten minutes: v1, v2, v3, events, impact (if the IRIS table is there), dashboard and report. It never seals.
The v1 and v2 runs must print the sealed fingerprints again (`2a0ace75…` and `554f6b7a…`): if one differs, stop
and find out why before going on. Then read the sheets below for each step. `python -m pipeline --only v3,report`
reruns some steps only.

To print the report: open it in Chrome or Safari, Print, A4, "Background graphics" on, save as PDF.
`python -m dashboard.report --team "Name, Name"` puts the team on the cover.

## 1 · RADAR peak forecast and dashboard (current core)

```
git pull
python -m forecast.run_v1
python -m impact.run        # optional: IRIS check, shown in 'Why RADAR' > limits
python -m dashboard.build
open outputs/real/dashboard/RADAR-BCN.html
```

The dashboard is the product and the pitch: see `docs/PITCH.md` for the 3-minute script and click path.

`forecast/run_v1.py` backtests the forecast on every 2024–2025 critical window at 7, 14 and 28 days ahead for four
visitor definitions, gives the verdict against the rule fixed in `config/forecast_config.json`, and forecasts every
critical window from September 2025 to August 2026 (`outputs/real/forecast/live/live_forecasts.csv`).
Read `outputs/real/forecast/FORECAST_SHEET.md`: the backtest, the sealed forecasts, the data-quality flags and the
alert section (do the alerts work, hotspots caught beyond the usual suspects, recurring hotspots, alerts per sealed
window). The sealed file `live/live_forecasts.csv` is never changed by the alerts; they go to `live/alerts_live.csv`.

## 1b · Model v2 and coverage (run once, report whatever it says)

```
git pull
python -m forecast.run_v2 --exclude-unverified
python -m dashboard.build
```

Read `outputs/real/forecast_v2/V2_SHEET.md`: section 1 = coverage (share of the extra visitors and of the hotspots
covered by the 10 barris each strategy picks 14 days ahead), section 2 = model v2 against last year's pattern
(same rule as v1). The rules are in `config/forecast_v2_config.json`, committed before this run: do not change them after
reading the sheet. If the v2 sealed file looks right, seal it (separate from the v1 seal, which stays as it is):

```
python -m forecast.run_v2 --exclude-unverified --seal
git add SEALED_FORECASTS.md && git commit -m "Seal model v2 forecasts" && git push
```

## 1c · Event footprints caused by the event (run once, report whatever it says)

```
git pull
python -m events.run
python -m dashboard.build
```

About 2-4 minutes. Read `outputs/real/events_product/EVENTS_SHEET.md`: for each event, does it move its host barri
beyond comparable days without it (placebo test), and which other barris does it fill in every edition. Rules in
`config/event_config.json`, committed before this run: do not change them after reading the sheet.

## 1d · Model v3: a weekly, probabilistic forecast (run once, report whatever it says)

```
git pull
python -m forecast.run_v3
python -m dashboard.build
```

About 2-3 minutes. Read `outputs/real/forecast_v3/V3_SHEET.md`. The verdict is tested on every ordinary week of
2024-2025, which no model has been scored on before: (a) does v3 rank the barris better than last year's pattern,
and (b) are its probabilities ("72% chance of +25% above its average day") better than seasonal climatology, with a
calibration table. Rules in `config/forecast_v3_config.json`, committed before this run. Seal with
`python -m forecast.run_v3 --seal` once committed, then commit and push SEALED_FORECASTS.md.

## 1e · Who makes the crowd: residents, visitors, tourists

The tourism tables count only people who live outside Barcelona. Residents moving between barris are in the daily
mobility tables. Make the daily mobility file once (the code map from `data_prep/aggregate_mobility.py` must exist):

```
python -m data_prep.aggregate_mobility_daily PATH_TO_MOBILITY_ZIP --out data/telefonica/mobility_daily_od.csv.gz
python -m people.run
```

Read `outputs/real/people/PEOPLE_SHEET.md`: who drives each peak, whether residents step aside where tourists arrive,
2023 → 2025 trends per group, and the event test on residents (e.g. Sant Joan). `pipeline/run_all.py` runs it when the file
exists. Rules in `config/people_config.json`, committed before the run.

## 2 · Seal the forecasts (once the dates are right)

Telefónica holds data after August 2025, so they can score our forecasts on windows we have never seen. Sealing
records only the SHA-256 fingerprint of the forecast file, plus the code commit, in `SEALED_FORECASTS.md`; the
numbers stay on your laptop. Anyone with the data can check out that commit, rerun and get the same fingerprint.

0. Read the **Data quality** table in `FORECAST_SHEET.md`: barris whose level relative to the city doubles or halves
   between years are flagged as data breaks and left out of the rankings. Tell the team which ones and when.
1. Check the future windows in `data/public/calendar_bcn_2023_2025.csv` whose `check` is `verify` (today: Mercè
   2025, ISE 2026, Marató 2026). Correct the dates and set `check` to `ok`, commit; or leave them out with
   `--exclude-unverified`.
2. Seal and publish the fingerprint:

```
python -m forecast.run_v1 --seal --exclude-unverified
git add SEALED_FORECASTS.md
git commit -m "Seal RADAR forecasts Sep 2025 - Aug 2026"
git push
```

Keep `outputs/real/forecast/live/live_forecasts.csv` exactly as it is (it is what the fingerprint proves).

## IRIS (public, already in the repo)

`data/public/open/iris_barri_day.csv.gz` is committed. To refresh it from Open Data BCN: `python -m data_prep.open_data`
(downloads to `data/open_raw/iris/`, writes the per-barri table), then commit it.

Do not edit a `config/*_config.json` after reading a real result. If a change is agreed, record it in the Follow-up Register
first; the sheets flag a settings file that differs from the committed one.
