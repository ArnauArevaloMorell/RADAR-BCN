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
(`mobility_monthly_od_codemap.csv`, made by `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv`).

## 1 · RADAR peak forecast (current core)

```
python run_forecast.py --check
python run_forecast.py
cat outputs/real/forecast/FORECAST_SHEET.md
```

Backtests the forecast on every 2024–2025 critical window (Easter, summer, Christmas, 15 recurring events) at 7, 14
and 28 days ahead, for four visitor definitions, and gives a verdict against the rule fixed in
`forecast_config.json` (RADAR must beat each barri's own last-year uplift, with a bootstrap interval above 0).
Figures in `outputs/real/forecast/figures/`.

## 2 · Which visitors count (done 28/11)

```
python run_decision.py
```

Result of 28/11: no definition chosen (the comparison days were high season too); the Regional share falls in every
holiday window; year-on-year growth does not persist. Kept for the record.

Do not edit a `*_config.json` or `decision_criteria.json` after reading a real result. If a change is agreed, record
it in the Follow-up Register first; the sheets flag a settings file that differs from the committed one.
