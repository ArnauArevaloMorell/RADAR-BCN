# RADAR·BCN · crowd weather for Barcelona

**A weekly forecast of where visitors will crowd in each of Barcelona's 73 barris, and four levers to act on it
without spending more.** Built on Telefónica Smart Steps mobile data (January 2023 – August 2025) for the
Telefónica · UPC · UPF data challenge.

Barcelona answers tourist crowds with budget: more cleaning, police and buses in the same central barris, every
peak. But every peak lands somewhere different. Year-on-year growth does not repeat; **where and when the crowds
land does**, barri by barri. RADAR forecasts it like the weather (how much busier than its own average day each
barri will be, and the chance that it is crowded) and turns it into four cheap levers:

| Lever | What it does |
|---|---|
| **Steer the crowd** | Every forecast hotspot comes with calm barris nearby, for tourist offices, hotels, tour and cruise operators and attraction time slots |
| **Schedule the city around its crowds** | Roadworks, closures, filming, markets and event permits go to each barri's calm weeks |
| **Share the tourist tax by who carries the load** | Crowded days per barri give a fair, checkable key for a neighbourhood fund |
| **Prove what works** | Placebo tests show what an event, or a policy, really adds |

## Results on real data (2024–2025, forecasts made only with data available at the time)

| Question | Result |
|---|---|
| If the city reinforces 10 barris two weeks before each peak, what share of the extra visitors do they hold? | **RADAR 66%** · the usual busiest barris 49% (+17 points, 90% interval [+9, +25], better in 21 of 26 peaks) · best possible 79% |
| Which share of the hotspots (+25% above their average day) does it find? | **RADAR 72%** · last year's pattern 64% · the usual busiest barris 25% |
| Does it rank who rises most better than each barri's own last year? | **Yes (model v2)**: rank correlation 0.50 vs 0.43, +0.07 [+0.01, +0.14], rule fixed before the run |
| Weekly chances of crowds, calibrated? | Model v3: rules fixed, run pending (`run_forecast_v3.py`) |
| What do events really add? | Placebo test: rules fixed, run pending (`run_events.py`) |

Every test had its rules committed **before** its single real run ([`*_config.json`](forecast_v2_config.json));
forecasts for September 2025 – August 2026 are **sealed** with public fingerprints in
[`SEALED_FORECASTS.md`](SEALED_FORECASTS.md), so Telefónica can score them on data we have never seen
(`python score_sealed.py`). The full story of how we got here, including what did not work, is in
[`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md); the pitch in [`docs/PITCH.md`](docs/PITCH.md).

## Run it

```
pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest
python run_all.py --mode synthetic      # fake data, everything end to end (no Telefónica data needed)
python run_all.py                       # real data in data/telefonica/ (local only), about ten minutes
python -m pytest -q                     # the test suite, on synthetic data and fake files in the real layout
```

Outputs: `outputs/<mode>/dashboard/RADAR-BCN.html` (the product, one offline file, with a **Present** mode for the
pitch) and `outputs/<mode>/report/RADAR-BCN_report.html` (the written report, print to PDF).


## Rules

1. **Confidentiality (risk R10).** The Telefónica data and anything derived from it never go to GitHub, chat or email.
   They live in `data/telefonica/` and `outputs/real/`, which git ignores; only `outputs/synthetic/` may be committed.
   Clear a notebook's outputs before committing it if it ever ran in real mode (`jupyter nbconvert --clear-output --inplace X.ipynb`);
   `test_confidentiality.py` fails otherwise. Shareable summaries carry ratios, ranks and hit counts only.
2. **Fix the rule before reading the result.** Every choice that decides success (what counts as growth, weights,
   visitor definition) is written in a config file before the real run and never tuned on 2025.
3. **Join on codes, never on names** (names differ between files, e.g. "el Poble-sec" vs "el Poble Sec").
4. **Synthetic results prove the code, not Barcelona.** The generators plant the answer.

## Run

```
pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest
python -m pytest -q
```

| Command | What | Real-data inputs |
|---|---|---|
| `python run_all.py [--only v1,v2,...]` | **everything, in order**: v1, v2, v3, events, impact, dashboard, report | as below |
| `python run_forecast_v2.py [--seal]` | model v2 + coverage; the product's forecast | tourism zip, code map |
| `python run_forecast_v3.py [--seal]` | model v3: weekly forecast with calibrated chances; who carries the load | tourism zip, code map |
| `python run_events.py` | event footprints caused by the event (placebo test) | tourism zip, code map |
| `python run_impact.py` | IRIS complaints vs crowds | outputs of the forecasts + IRIS table |
| `python build_report.py [--team "..."]` | the written report (`outputs/real/report/RADAR-BCN_report.html`, print to PDF) | outputs of the steps above |
| `python score_sealed.py` | scores the sealed forecasts on Smart Steps data after Aug 2025 (for Telefónica) | newer tourism zip |
| `python run_forecast.py [--check] [--seal]` | **RADAR peak forecast v1**: backtest on every 2024-2025 critical window, verdict against the fixed rule, sealed forecasts to Aug 2026 | tourism zip, code map |
| `python build_dashboard.py` | the dashboard (`outputs/real/dashboard/RADAR-BCN.html`, local only) | outputs of `run_forecast.py` |
| `python run_decision.py [--check]` | which visitors count: critical periods under 4 definitions, decision sheet | tourism zip, code map |
| `python run_periods.py [--visitors X]` | critical periods on daily data (one definition) | tourism zip, code map; daily mobility optional |
| `python run_iteration3.py` | monthly index, weight check, 2025 validation, ranking, clusters, map, profile sheets | monthly mobility, tourism zip |
| `07_event_impact.ipynb` (`python build_notebook_07.py` rebuilds it) | event effect in the host barri and by distance | as `run_periods.py` |
| `06_outlook_and_drivers.ipynb` | recalculation on the last 12 months and outlook Sep 2025 – Aug 2026 | as `run_iteration3.py` |

Add `--mode synthetic` to any runner to check it end to end on fake data. Real-data inputs, made once:

| File in `data/telefonica/` | Made by |
|---|---|
| `output_limite_legal_turismo_v2.zip` | the tourism zip from the team Drive, copied as is |
| `mobility_monthly_od.csv` + `_codemap.csv`, `_coverage.csv` | `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv` |
| `mobility_daily_od.csv.gz` (optional, flows) | `python aggregate_mobility_daily.py PATH_TO_MOBILITY --out data/telefonica/mobility_daily_od.csv.gz` |

`python profile_telefonica.py PATH ...` prints the structure of a delivery (headers, formats, code lengths) without any counts.

## Code map

| Layer | Files |
|---|---|
| Reading the data | `telefonica_io.py` streaming reader · `codes.py` barri codes (8/9 digits, checked against names) · `tourism.py` T1/T2/T4/T5 loaders · `aggregate_mobility.py`, `aggregate_mobility_daily.py` · `profile_telefonica.py` |
| Monthly index | `indicators.py` pressure, growth, mix · `spillover.py` · `eti.py` index, baseline, rankings · `validation.py` · `pipeline.py` · `clusters.py` · `riskmap.py` · `outlook.py` · `iteration3.py` + `run_iteration3.py` + `iteration3_config.json` |
| Product models | `forecast_v2.py` + `run_forecast_v2.py` + `forecast_v2_config.json` (v2, coverage) · `forecast_v3.py` + `run_forecast_v3.py` + `forecast_v3_config.json` (weekly, probabilities) · `uses.py` (who carries the load) · `run_events.py` + `event_config.json` (event placebo footprints) · `run_all.py` · `build_report.py` · `score_sealed.py` |
| Peak forecast | `forecast.py` + `run_forecast.py` + `forecast_config.json` (fixed before the real run) + `live_config.json` (sealed forecasts) · `actions.py` + `action_config.json` (alerts) · `build_dashboard.py` + `dashboard_template.html` · `SEALED_FORECASTS.md` |
| Daily approach | `periods.py` + `run_periods.py` + `periods_config.json` · `run_decision.py` + `decision_criteria.json` |
| Events | `events.py` (venue → host barri, rings, placebo, decay, flows) · `build_notebook_07.py` |
| Public data | `data/public/`: Padró 2023–2025, barri boundaries (CC BY 4.0), calendar of periods and events, venue register, sourced event list (`events_bcn_2023_2025.csv`) |
| Open data | `open_data.py`: downloads IRIS citizen requests, the tourist housing register, the city's tourism-intensity, effects, HUT-density and PEUAT maps, and Inside Airbnb; writes per-barri tables to `data/public/open/` (sources and licences in its `SOURCES.md`) |
| Impact on residents | `impact.py` + `run_impact.py` + `impact_config.json` (fixed before looking at IRIS): do barris that get busier than their average day also get more cleaning, noise and civic complaints (IRIS)? How much (+10% visitors -> +X% complaints, within each window)? And an early check of the sealed forecasts with IRIS up to March 2026 |
| Fake data for tests | `make_synthetic.py`, `make_synthetic_daily.py`, `make_synthetic_events.py`, `fixture.py` (fake files in the real layout) |
| Docs | `docs/`: data dictionary, methodology, venue rule, PM inputs (drafts) |

## Method in brief

- **Visitor pressure** = unique visitors per resident (never summed over days, months or barris). **Growth** = log
  year-on-year change of pressure, same months, minus the city. **Visitor mix** = change in international and tourist
  shares, minus the city. **Spillover** = share of a barri's inbound visitor trips that come from already-saturated barris.
- **Index** = mean of the four robust z-scores, equal weights fixed in advance. **Baseline** = rank by current pressure.
  **Validation**: built on data up to Dec 2024, tested on Jan–Aug 2025 (precision@10 vs baseline vs chance); a test
  rewrites all 2025 data and checks the index does not move.
- **Critical periods**: every day is typed (ordinary weekday/weekend, holiday, period, event); each window is compared
  with weekday-matched ordinary days around it, beyond the city; then year on year.
- **Barris under 5,000 residents are never ranked** (7 barris, risk R9). Cells under 15 visitors are suppressed in the
  source and are never turned into zero.

## Known limits (state them in the report)

- 8 months of 2025, about 60 eligible barris, k = 10: one hit moves precision by 10 points; a 1–2 hit gap is noise.
- The 2025 "truth" is built from the same pressure measure as the growth input, so a growth-only variant looks good by
  construction.
- "At risk" is a rank cut (top 25% of rated barris), so "≥ 5 emerging barris outside Ciutat Vella" is near-automatic;
  report how many keep their level across scenarios.
- Per-resident ratios move with the denominator (la Marina del Prat Vermell +71% residents 2023→2025).
- Fira Gran Via is outside Barcelona; its events are read through the gateway barri (la Marina de Port), not the venue.
  The sealed MWC 2026 forecast puts la Marina de Port at +118%, so the gateway does pick up the congress.
- Forecast skill fades with lead time: useful up to about 4 months ahead, gone at 11 months.
- Christmas peaks are led by residential barris (family visits by national visitors), not by the tourist centre: in
  Christmas 2025 la Salut rose 45 points above the city and la Font d'en Fargues 33, both flagged in advance.
- Event footprints repeat: Primavera Sound lifts el Besòs i el Maresme about 200 points above the city; MWC 2025 lifted
  la Marina de Port 272 points (the Fira Gran Via gateway); the Marathon lifts el Clot.
