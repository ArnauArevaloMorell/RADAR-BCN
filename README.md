# RADAR·BCN · a crowd forecast for Barcelona

**Before every peak, which of Barcelona's 73 barris will be busier than their own average day, by how much, and
what to do.** Built on Telefónica Smart Steps mobile data (January 2023 – August 2025) for the
Telefónica · UPC · UPF data challenge.

Barcelona plans tourist pressure by habit and static maps: more cleaning, police and transport in the centre,
every peak. But every peak lands somewhere different. Year-on-year growth does not repeat; **where and when the
crowds land does**, barri by barri. Before every peak (Easter, summer, Christmas and 15 recurring events) RADAR gives
each barri its crowd weather (calm, watch, prepare, act), how much busier than its own average day it will be, and
what to do, from two weeks to four months ahead.

## Results on real data (2024–2025, forecasts made only with data available at the time)

| Question | Result |
|---|---|
| If the city reinforces 10 barris two weeks before each peak, how close is it to the best possible choice (the best 10, picked with hindsight = 100%)? | **RADAR 84%** · the usual busiest barris 62% · random 20%. In raw terms: 66% of the extra visitors, against 79% for the best possible and 49% for the usual busiest barris (+17 points, 90% interval [+9, +25], better in 21 of 26 peaks) |
| And on hotspots (+25% above their average day)? | **RADAR 77% of the best possible** · the usual busiest barris 27% · random 17% (raw: 72% and 25% of all hotspots; best possible 93%) |
| Does it rank who rises most better than each barri's own last year? | **Yes (model v2)**: rank correlation 0.50 vs 0.43, +0.07 [+0.01, +0.14], rule fixed before the run |
| Can a model v3 (weekly, with probabilities) do better? | **Yes, v3 now drives the dashboard.** On 81 weeks never used to choose a model it beats last year's pattern (+0.045, [+0.003, +0.087]) and its chances beat seasonal climatology (Brier skill +0.37, [+0.29, +0.45]); on the 26 peaks it ranks as well as v2 (0.51) |
| What do events really add? | **12 events proven** against comparable days without them (placebo windows): MWC +145% on la Marina de Port, Primavera Sound +139% on el Besòs, Festa de Gràcia +75%, ISE +65%, Godó +24%, Festa de Sants +12%, plus Cruïlla, Sónar, the Marathon, Sant Jordi and Smart City Expo. Sant Joan is proven for overnight tourists on the beaches (la Barceloneta, el Poblenou, la Vila Olímpica), read on 23 June, the night of the revetlla. The first test was pre-registered; the second and the local test (±14 days, both directions, the one the dashboard shows) were added after the first real run and are labelled as such |
| Residents and tourists | Where tourists rise at a peak, residents rise too: correlation across barris +0.46 [+0.42, +0.50] over the 2024–25 peaks (residents from the daily mobility data) |
| Do complaints follow the crowds? | No: IRIS cleaning, noise and civic requests do not track the peaks (+0.02, [−0.03, +0.07]) |

Every forecast test had its rules committed **before** its single real run ([`*_config.json`](forecast_v2_config.json)); event tests added after the first run are labelled as such;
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
   They live in `data/telefonica/` and `outputs/real/`, which git ignores; only synthetic outputs may be committed
   (`test_confidentiality.py` checks it). Everything shared is a ratio, percentage, probability or rank.
2. **Fix the rule before reading the result.** Every test has its rules in a `*_config.json` committed before its single
   real run; each sheet flags a config that changed since.
3. **Join on codes, never on names** (names differ between files, e.g. "el Poble-sec" vs "el Poble Sec").
4. **Synthetic results prove the code, not Barcelona.** The generators plant the answer.

## Commands

Add `--mode synthetic` to any runner to check it end to end on fake data.

| Command | What |
|---|---|
| `python run_all.py [--only v1,v2,...]` | everything below, in order, then the dashboard and the report |
| `python run_forecast.py [--seal]` | peak forecast v1: backtest of every 2024–2025 peak, alerts, sealed forecasts (seals 1–2) |
| `python run_forecast_v2.py [--seal]` | model v2 + coverage of the extra visitors (seal v2) |
| `python run_forecast_v3.py [--seal]` | model v3: weekly forecasts with calibrated chances; drives the dashboard if it beats v2 |
| `python run_events.py` | what each event really adds: placebo test (first test) and the declared second test |
| `python run_people.py` | who makes the crowd: residents, visitors from outside, overnight tourists (needs daily mobility) |
| `python run_impact.py` | do IRIS complaints follow the crowds? |
| `python build_dashboard.py` | the product: `outputs/<mode>/dashboard/RADAR-BCN.html` (one offline file, Present mode) |
| `python build_report.py` | optional written report generated from the same results |
| `python explain_event.py --event sant_joan` | one event broken down: which visitor groups (international, national, regional, overnight) rise or fall in which barris, and on which days |
| `python score_sealed.py` | scores the sealed forecasts on Smart Steps data after August 2025 (for Telefónica) |
| `python open_data.py` | downloads IRIS from Open Data BCN and writes `data/public/open/iris_barri_day.csv.gz` |

Real-data inputs in `data/telefonica/`, made once:

| File | Made by |
|---|---|
| `output_limite_legal_turismo_v2.zip` | the tourism delivery, copied as is |
| `mobility_monthly_od_codemap.csv` (and the monthly aggregate) | `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv` |
| `mobility_daily_od.csv.gz` (residents) | `python aggregate_mobility_daily.py PATH_TO_MOBILITY --out data/telefonica/mobility_daily_od.csv.gz` |

## Code map

| Layer | Files |
|---|---|
| Reading the data | `telefonica_io.py` streaming reader · `codes.py` barri codes · `tourism.py` tourism tables · `aggregate_mobility.py`, `aggregate_mobility_daily.py` · `barris.py` (register, codes, minimum size) |
| Days, peaks and panels | `periods.py` + `periods_config.json` (calendar, day types, daily panels, window statistics) |
| Forecast models | `forecast.py` + `run_forecast.py` + `forecast_config.json` + `live_config.json` (v1) · `forecast_v2.py` + `run_forecast_v2.py` + `forecast_v2_config.json` · `forecast_v3.py` + `run_forecast_v3.py` + `forecast_v3_config.json` · `SEALED_FORECASTS.md` · `score_sealed.py` |
| Alerts and measures | `actions.py` + `action_config.json` |
| Events | `events.py` (venue → host barri, placebo test) + `run_events.py` + `event_config.json` · `explain_event.py` · venue rule in `docs/EVENT_VENUES.md` |
| Who makes the crowd | `people.py` + `run_people.py` + `people_config.json` |
| Complaints (IRIS) | `open_data.py` · `impact.py` + `run_impact.py` + `impact_config.json` |
| Product | `build_dashboard.py` + `dashboard_template.html` · `build_report.py` · `run_all.py` · `common.py` (shared helpers) |
| Public data | `data/public/`: Padró 2023–2025, barri boundaries (CC BY 4.0), calendar of periods and events, venue register, sourced event list, IRIS per barri and day |
| Fake data for tests | `make_synthetic_daily.py`, `make_synthetic_events.py`, `fixture.py` (fake files in the real layout) |
| Docs | `docs/PITCH.md` (3-minute script) · `docs/PROJECT_LOG.md` (how we got here) · `docs/DATA_DICTIONARY_DRAFT.md` · `docs/EVENT_VENUES.md` · `RUN_REAL_DATA.md` |

## Known limits

- Two and a half years of data: forecasts lean on one or two earlier editions of each peak; skill fades after about
  four months, so forecasts further ahead are labelled provisional.
- Per-resident ratios move with the denominator (la Marina del Prat Vermell +71% residents 2023→2025).
- Fira Gran Via is outside Barcelona; its events are read through the gateway barri (la Marina de Port).
- Barris under 5,000 residents are never ranked; 8 barris with breaks in the mobile data are left out of rankings.
- The tourism tables count only people from outside Barcelona; residents come from the mobility tables (trips).
