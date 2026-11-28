# RADAR-BCN · Emerging touristification in Barcelona's 73 barris

Which barris are becoming touristified before it shows in the usual numbers? Built on Telefónica Smart Steps data
(daily mobility and tourism by barri, Jan 2023 – Aug 2025) and the public Padró. `main` is the only branch.

## Where we are (28/11/2026)

| | Status |
|---|---|
| Reading the real Telefónica files | **Done.** 32 of 32 months, 73 of 73 barris matched |
| Monthly index (pressure, growth, visitor mix, spillover; equal weights) vs baseline | Built, run on real data: **no better than chance** in the 2023–24 weight check and the 2025 validation. Half-year averages blur the signal |
| New approach: critical periods on daily data (Christmas, Easter, summer, events) | Built and run once on real data. **Easter and summer came out below ordinary days**, which points at Regional visitors (mostly commuters) swamping the measure |
| Which visitors count (`run_decision.py`, run on real data 28/11) | No definition chosen: the test compared peaks with June/September and March/May, which are high season too. It did confirm the commuter effect: in every holiday window the Regional share falls 4-6 points and the international share rises 5-8. **Year-on-year growth does not persist under any definition** (Spearman negative in 10 of 12 checks) |
| **Core: RADAR peak forecast** (`run_forecast.py`) | **Run on real data 28/11.** 14 days ahead, RADAR ranks which barris rise most in a critical window with Spearman 0.47 over 26 windows of 2024-2025 (0.63 for Easter, summer and Christmas); about half of its top-10 forecast risers are real top-10 risers (chance 15%). Same picture at 7 and 28 days and for every visitor definition. The pre-registered test (RADAR beats each barri's own last-year pattern with the 90% interval above 0) is **not met at 14 days** (+0.04, [-0.01, +0.09]); it is met at 7 days (+0.08, [+0.03, +0.13]), reported, not used to choose. Finding: **a barri's tourist calendar repeats; its growth does not** |
| Sealed forecasts Sep 2025 - Aug 2026 | 14 windows sealed from data up to 31 Aug 2025 ([`SEALED_FORECASTS.md`](SEALED_FORECASTS.md)); Telefónica can score them on data we have not seen. Skill horizon measured on 2024-2025: Spearman 0.49 at 1-4 weeks, 0.46 at 4 months, 0.20 at 7 months, none at 11 months, so each sealed window carries a confidence label |
| Data quality | 8 barris change their level relative to the city by more than 2x between the same month of two years (Can Peguera, Vallbona, Ciutat Meridiana, Canyelles, la Clota, Baró de Viver, el Turó de la Peira, Verdun; all on the northern edge, none touristic): data breaks, kept in the files but left out of rankings |
| **Product: RADAR·BCN crowd forecast** (dashboard) | `build_dashboard.py` + `dashboard_template.html`: one offline HTML file that is also the pitch ([`docs/PITCH.md`](docs/PITCH.md): 3-minute script with click path, customers, hard questions). **Forecast**: crowd-weather map (calm, watch, prepare, act) or % vs each barri's average day for every sealed peak, an automatic briefing with Print and CSV export, barri drawer with measures. **Events**: footprint of each recurring event (which barris it fills, by how much, past editions) and the next edition. **My barri**: each barri's tourism calendar, peak by peak, and its next big peak with what to do. **Why RADAR**: the story (problem, insight, product, who pays, proof, roadmap, limits). **Proof**: forecast vs what happened for every 2024-25 peak, scorecard, evidence, calendar heatmap, sealed fingerprint. Links keep the state (`#tab=ev&e=primavera`) |
| **Model v2 and coverage** (`run_forecast_v2.py`, `forecast_v2.py`, `forecast_v2_config.json`) | Rules fixed 28/11 before any real run. **Coverage:** if the city can reinforce 10 barris before each peak, which share of the extra visitors (above each barri's average day) and of the hotspots (+25% or more) does each choice cover: RADAR, last year's pattern, the usual busiest barris, random, best possible with hindsight. **Model v2:** v1 plus weekday-fair last year, every past edition, weekend mix, event neighbours and weighted training; same success rule as v1 against last year. Its sealed forecasts go to a separate file and seal; the v1 seal is untouched. **Run on real data 28/11, both tests passed.** Coverage, 10 barris picked 14 days ahead, 26 windows: RADAR v2 66% of the extra visitors vs the usual busiest barris 49% (+16.9 points, 90% interval [+9.4, +24.8], better in 21 windows), last year's pattern 64%, best possible 79%; hotspots found 72% vs 25% (last year 64%). Model v2 vs last year at 14 days: Spearman 0.50 vs 0.43, +0.074 [+0.011, +0.138] (v1 was +0.04, not met). v2 minus v1 +0.034 [-0.007, +0.075]. **The dashboard now runs on model v2** (`forecast_v2/product/`, `build_dashboard.py --model v1` for the old one) |
| **Model v3: weekly, probabilistic** (`run_forecast_v3.py`, `forecast_v3.py`, `forecast_v3_config.json`) | Rules fixed 28/11 before any real run. A forecast for every week, not only the peaks, with a calibrated chance that each barri ends +25% above its average day (like "70% chance of rain"). Adds the neighbours' last-year pattern and the international-only pattern. Primary test on the 2024-2025 ordinary weeks, never scored before: ranking vs last year and Brier skill vs seasonal climatology. Also computes who carries the load (`uses.py`: crowded days per year and three ways to share a tourist-tax fund). Not yet run on real data |
| **Event footprints caused by the event** (`run_events.py`, `events.py`, `event_config.json`) | Rules fixed 28/11 before any real run. Each edition of each event is compared with 30 placebo pseudo-events (same length, same weekday, same season, no event): a barri is in the footprint only if it stands out in every edition (p <= 0.10, at least 2 editions) by at least +10%; the host is "proven" if it stands out in most editions. Holidays at the ends of an event are trimmed (placebos are never holidays). On synthetic data it finds the 3 planted events and not the control (Sónar). Feeds the Events tab ("Caused by the event" / "Busy vs average day"). Not yet run on real data; venue rule in [`docs/EVENT_VENUES.md`](docs/EVENT_VENUES.md) |
| Clusters, risk map, profile sheets, outlook | Built (`run_iteration3.py`, notebook 06), on the monthly index |
| **Alert levels and recommended measures** (`actions.py`, `action_config.json`) | Headline per barri and window: **how much busier than its average day** (its ordinary days in the year before the forecast date) it will be. Levels (version 2, 28/11): the version-1 rules (load and surge among the rated barris) gated by being at least +10% above its average day, and anything +50% above its average day is at least PREPARE. Version 1 on real data (kept in `action_config.json`, history): about 5 hidden hotspots per window outside the 25% most loaded; RADAR caught 30%, last year's pattern 36%, a static map none. Version 2 was made because version 1 could flag a barri below its own normal; to be rerun |
| Final notebook, report | Not started |

Tests: `python -m pytest -q` (200 tests, ~2.5 min, synthetic data and fake files in the real layout).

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
| `python run_forecast.py [--check] [--seal]` | **RADAR peak forecast**: backtest on every 2024-2025 critical window, verdict against the fixed rule, sealed forecasts to Aug 2026 | tourism zip, code map |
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
