# RADAR-BCN · Team 101C · code pack v0.6 (Iteration 3 runner; indicators, index, validation, clusters, map, profile sheets, outlook)

Start with `TEAM_HANDOFF.md` (who can do what now) and `docs/` (drafts of the data dictionary, methodology and PM inputs).
This file is the technical reference. Everything below is built and tested on synthetic data only unless it says otherwise.

## Status: what is verified and what is not

| | |
|---|---|
| Code runs end to end, 158/158 tests pass | **Yes**, on synthetic flows, on fake files in the *real* column layout, and on the real public population file |
| Pipeline recovers a planted signal | **Yes**: 7 of 8 planted emerging areas land in the top 10; Spearman 0.53 vs later growth (7 of the top 10 match, ~1.8 expected by chance) |
| Reads the real Telefónica files | **Yes** (Iteration 2 report): 32 of 32 months, 73 of 73 barris matched, loaders adapted to the monthly delivery |
| The idea works on real data | **Unknown.** The synthetic generator plants the answer, so recovery shows the code is right, not that spillover predicts anything in Barcelona. That is what 1.4.7 will test |

## One branch: `main` (28/11/2026)

`main` is the only branch. All earlier team branches are merged into it: `iteration-3-runner` (Pol: Iteration 3 runner, critical periods), `events_test`
(Oscar: event rings and placebo, `events.py`, notebook 07), `events_affectation` (Oriol: daily event impact model,
`event_impact.py`, the event list) and `porposals_test` (Oriol: learned-weight experiments, not blind). History was rewritten on 28/11: re-clone, or `git fetch` then `git reset --hard origin/main`.

- **Next: which visitors count.** `python run_decision.py` runs the critical periods under four visitor definitions and applies criteria fixed in `decision_criteria.json` before any real run. Step by step: `RUN_REAL_DATA.md`.

- **Event venues** follow one rule (`docs/EVENT_VENUES.md`): host = the barri that contains the venue, else the
  nearest one. Primavera Sound / Cruïlla → 70 el Besòs i el Maresme; Fira Gran Via (L'Hospitalet) → 13 la Marina de
  Port as the gateway barri; Fira Montjuïc stays in 11 el Poble-sec.
- **Confidentiality:** only `outputs/synthetic/` may be committed, and `test_confidentiality.py` fails if a committed
  notebook still carries output of a real run. Clear outputs before committing.

## Iteration 3: one command (WBS 1.4.1 - 1.4.10)

```
pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest
python run_iteration3.py --mode synthetic      # check the code end to end on FAKE data (~15 s)
python run_iteration3.py                       # real data, locally only (risk R10)
```

Before the real run, these must exist (Iteration 2 produced them):

| File | Made by |
|---|---|
| `data/telefonica/mobility_monthly_od.csv` (+ `_codemap.csv`, `_coverage.csv`) | `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv` |
| `data/telefonica/output_limite_legal_turismo_v2.zip` | copy the tourism zip there, or set `paths.tourism_zip` in `iteration3_config.json` |
| `data/public/barris.geojson` | shipped (Ajuntament de Barcelona / CartoBCN, CC BY 4.0, via github.com/martgnz/bcn-geodata) |

**The run stops before the 2025 validation until the team decisions are confirmed.** The first real run does the data-quality
check and the 2023-2024 weight check (Follow-up Register R2), then exits with code 2. Agree with the mentor the hit rule, the
saturated set and the visitor segments, read the weight check, write the decisions in `iteration3_config.json`, set
`"decisions_confirmed": true` (with `decided_on` and `decided_with`) and run again. The run records the decisions in
`decisions_lock.json`; if they change after the first 2025 run, every output says so (that would be tuning on the test).

| Decision (`iteration3_config.json`) | Default | Options |
|---|---|---|
| `hit_rule` | `top_quartile` | `top_tercile`, `above_city` |
| `k` | 10 | 3-30 |
| `segments` (mobility) | Internacional, Nacional, Regional | any subset, `Residente` included |
| `saturated.method` | `top_k_pressure`, k = 10 | `top_k_pressure_floor` (+ `min_mean_visitors`), `list` (+ codes) |
| `weights` | equal | any non-negative weights, fixed before 2025 |
| `risk_cuts` | 10% / 25% / 50% | three cumulative shares |
| `profile_sheets.which` | `at_risk` (Very high + High) | `at_risk_and_saturated`, `all` |

What it writes to `outputs/real/iteration3/` (gitignored):

- `summary.md` (read first) and `summary.json`: decisions, data quality, saturated set, weight check, 2025 validation (index vs
  baseline vs chance), Charter objectives 1, 2, 4, 5, sensitivity, the missing-days check (issue I17), top emerging barris, clusters
- `tables/`: `risk_ranking.csv` (1.4.8: every barri with index, ranks, risk level, components, drivers, cluster), `validation_2025.csv`,
  `weight_check_2023_2024.csv`, `sensitivity.csv`, `validation_hit_rule_sensitivity.csv`, `cluster_profiles.csv`, `data_quality.json`
- `figures/`: validation precision, variants, index-vs-2025 scatter, sensitivity, top emerging barris, clusters, risk map (real geometry)
- `profile_sheets.pdf` (1.4.10): one page per at-risk barri (risk, drivers, components, origin of visitor trips, pressure and mix over time)
- `Team101C.Iteration3Results.v0.1.zip`: all of the above. Aggregated only: no trip or visitor counts (a test checks the columns),
  but still derived from confidential data, so share it only as the team agreed.

Sensitivity runs (hit rule, mobility segments, saturated set) are **reported, never used to choose**. Issue I17: spillover is a share of
inbound trips, so scaling a month with a missing day cancels out; the run measures it instead of assuming it.

## New approach after the mentor session: critical periods (daily data)

The 2023-2024 weight check and the 2025 validation showed that half-year averages over all barris blur the signal
(years look alike: summer grows and other months compensate). Following the mentors, this approach catalogues the days
first and looks at the critical periods (Christmas, Easter, summer, events) at daily and weekly grain, comparing each
period with ordinary days of the same year as well as with the same period of the year before.

```
# once: daily trips by barri and segment (optional, only for the flow analysis; a few minutes)
python aggregate_mobility_daily.py data/telefonica/output_limite_legal_M*.zip --out data/telefonica/mobility_daily_od.csv.gz

python run_periods.py --mode synthetic      # FAKE data, ~10 s
python run_periods.py                       # real data, locally only (risk R10)
```

It reads the DAILY tourism tables already inside the tourism zip (T5 `visitantes_unicos_barrio_date_dt`, T2
`visitantes_unicos_municipio_date_dt`) with the code map from Iteration 2, and the calendar in
`data/public/calendar_bcn_2023_2025.csv` (holidays, Christmas 22 Dec - 6 Jan, Holy Week, Jul-Aug, MWC, Primavera Sound,
Sónar, Sant Joan, Festa de Gràcia, La Mercè; rows marked `verify` need a date check). Settings: `periods_config.json`.

| Step | What it gives |
|---|---|
| Day catalogue | every day typed: ordinary weekday / weekend, holiday, critical period, event (`day_catalogue.csv`) |
| Window uplift | per barri and window: visitors per resident vs weekday-matched ordinary days around it, beyond the city |
| Sanity check | can the data see Primavera Sound at the Fòrum (70) and the Festa de Gràcia (31)? If not, it sees nothing |
| Cross-year | Easter 2024 vs Easter 2023, summer 2025 vs summer 2024, ... relative to the city, next to the old Jan-Aug view |
| Years look alike? | spread of the year-on-year change across barris, average vs peaks, and whether changes persist |
| Barri catalogue | what drives each barri's peaks (summer, Christmas, Easter, an event, weekends, none), from 2023-2024 only |
| Weekly heatmap | every barri's weeks against its own normal week, beyond the city |
| Signal check | does peak growth 2023->24 anticipate peak growth 2024->25 better than the current peak level and the old view? |
| Flows | with daily mobility: which barris receive extra visitor trips in each window and from where |

Outputs in `outputs/real/periods/` (gitignored): `summary.md` (read first), `tables/`, `figures/` and
`Team101C.CriticalPeriods.v0.1.zip` (ratios, uplifts, shares and ranks only; a test checks no count column is in it).
Watch for regression to the mean: a window that was unusually high one year tends to fall back the next, so the
persistence column often comes out negative. That is the bar a real signal has to clear.

## Definition

For destination neighbourhood *j* and month *m*, with *S* = the set of already-saturated areas:

- `spill_trips(j,m)` = trips arriving in *j* from areas in *S* (origin ≠ j)
- `spill_share(j,m)` = `spill_trips / inbound_trips`   ·   `spill_per_1k(j,m)` = `spill_trips / residents × 1000`
- `share_yoy_pp(j,m)` = change in `spill_share` vs **the same month a year earlier** (percentage points)
- `rel_to_city_pp(j,m)` = `share_yoy_pp` minus the same quantity for all non-saturated areas pooled
- **`spillover_z`** = robust z-score (median/MAD, centred on eligible areas) of the window-average `rel_to_city_pp`

Validation setup (matches the Charter): the saturated set uses 2023–2024 only (a test proves 2025 is never seen); the indicator window is Jan–Aug 2024 vs Jan–Aug 2023; the later growth it should anticipate is Jan–Aug 2025.

An area is **eligible for ranking** if it is not in *S*, has ≥ 5,000 residents (risk R9), at most 50% censoring and ≥ 4 valid months. `spillover_z` is still computed for every area with data, so the composite index can cover ≥ 95% of neighbourhoods (Charter objective 4); only the rank excludes ineligible ones.

## Run it

```
pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest nbformat nbconvert ipykernel
python -m pytest -q                      # 158 tests, ~2 min
jupyter nbconvert --to notebook --execute --inplace 04_spillover_indicator.ipynb     # spillover, synthetic mode
jupyter nbconvert --to notebook --execute --inplace 05_index_and_validation.ipynb    # index + 2025 validation, synthetic mode
```

**Dry run of the real-data tools on FAKE files** (no confidential data needed):

```
python fixture.py --out /tmp/fake_movilidad.zip
python profile_telefonica.py /tmp/fake_movilidad.zip
python aggregate_mobility.py /tmp/fake_movilidad.zip --out /tmp/fake/monthly.csv
```

**On the real data (locally, never through a third party; risk R10):**

1. `python profile_telefonica.py PATH_TO_MOBILITY PATH_TO_TOURISM_ZIP --out profile_report.txt`
   Reads the first 500k rows of every file and prints **structure only** (header, delimiter, table type, date format,
   code lengths, categories such as `origen`, and how the barrio codes match the official names). No trip or visitor
   counts. Send that report to Arnau, who adapts the loaders if anything differs from the data dictionary.
2. `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv`
   Streams the daily file in chunks (~1–2 GB RAM), keeps barrio-to-barrio rows, sums per month × visitor segment ×
   origin × destination, maps the codes to `01`–`73` **by name** (it stops if fewer than 95% of the 73 barris are
   covered), and writes the table plus `_coverage.csv` (days present per month), `_codemap.csv` and `_quality.txt`.
3. Put the tourism zip in `data/telefonica/` (name as in the config cell of notebook 05).
4. In notebooks 04 and 05 set `MODE = "real"` (visitor segments are the default; add `"Residente"` to `SEGMENTS`
   for the sensitivity run) and run top to bottom. Outputs go to `outputs/real/` (gitignored, confidential).

## What the data dictionary changed

- **Mobility has a visitor segment** (`origen`: Internacional / Nacional / Regional / Residente). The indicator now counts
  non-resident trips only (open decision 2 below is mostly answered).
- **Barrio codes** look like `80190101` (8 digits, leading zero lost) in one file and `080190101` elsewhere: normalised
  to 9 digits (risk R3). The 4 digits after `08019` are undocumented; two readings fit the two examples in the PDF
  (district + sequence, or district + official number). `codes.py` tests both against the barrio names in the mobility
  file and refuses to continue if neither reproduces them.
- **The file is daily**, `month` is only 1–12 (the year comes from `day`), `viajes < 15` is 0 per day and per segment.
- **Tourism files carry codes but no barrio names**: they reuse the code map built from mobility.

## Index and validation (notebook 05; WBS 1.4.1–1.4.3, 1.4.5–1.4.8)

| Piece | Definition (Work Plan v0.3) | Code |
|---|---|---|
| Visitor pressure 1.4.1 | unique visitors per resident, window mean; never summed over months, days or barris | `indicators.py` |
| Growth 1.4.2 | log year-on-year change of pressure, same months, minus the city (T1 series) | `indicators.py` |
| Visitor mix 1.4.3 | year-on-year change in international share and in tourist share, minus the city | `indicators.py` |
| Spillover 1.4.4 | share of inbound visitor trips from already-saturated barris (notebook 04) | `spillover.py` |
| Baseline 1.4.5 | rank by current visitor pressure | `eti.py` |
| Index 1.4.6 | mean of the four robust z-scores, **equal weights fixed before looking at 2025** | `eti.py` |
| Validation 1.4.7 | built on ≤ Dec 2024, tested on Jan–Aug 2025; precision@k of index vs baseline | `validation.py`, `pipeline.py` |
| Ranking 1.4.8 | `eti_rank_all` (everyone eligible) and `eti_emerging_rank` (not already saturated) | `eti.py` |

What is enforced in code and tested: NA (<15 visitors) is never turned into 0; segments are added only within one barri and one month; the city total
comes from T1, never from adding barris; months with fewer than 3 of 5 segments are not compared; barris under 5,000 residents are never ranked;
rewriting every 2025 value leaves the index unchanged (no look-ahead); the index covers ≥ 95% of barris on the fake data.

**Decisions the team must take (I made a default so the code runs; none is in the Work Plan):**

1. **What counts as "real 2025 growth".** Default: relative growth in the top quartile of barris. The notebook prints the verdict under three rules
   (top quartile, top tercile, above the city). Agree the rule with the mentor *before* reading the real result and then do not change it.
2. **Weights.** Equal. Variants (drop pressure, one component alone) are reported, not selected: choosing the best on 2025 would tune on the test.
3. **Pressure inside the index.** It is a component, so saturated barris can rank high in `eti_rank_all`; the *emerging* ranking leaves them out.
   The baseline is compared against the first, objectives 1–2 use the second.
4. **City benchmark.** T1 (true city-level unique visitors). If T1 is unusable the code falls back to the median barri and says so in `benchmark`.
5. **Growth is per resident**, so a barri whose population jumped (Marina del Prat Vermell +71%) can show falling pressure while visitors rise.

**Weight check inside 2023-2024 (Follow-up Register R2):** `pipeline.run_weight_check` repeats the validation one year earlier (train Jan-Jun 2024, test Jul-Dec 2024, saturated set from 2023) so the weightings can be examined **before** the 2025 validation; a test proves it never reads 2025. Equal weights remain the default unless the team decides otherwise and records it first.

**Statistical honesty:** 8 months, ~60 eligible barris, k = 10: one hit = 10 points of precision. A 1–2 hit gap between index and baseline is noise.
The "truth" is built from the same visitor-pressure measure as the growth indicator, so a growth-only variant looks good by construction; what the
other components add is the real question.

**Experimental learned weights:** `run_ml_validation.py` fits a separate model for each of 16 predefined feature methods. It uses Jan-Jun 2024
robust-z indicators to learn which barrios enter the top quartile of relative visitor-pressure growth in Jul-Dec 2024, then applies the frozen
weights to Jan-Dec 2024 indicators and evaluates Jan-Aug 2025. `weight_learning.py` implements regularised logistic regression with non-negative
weights that sum to one (`alpha = 0.05`). Alternative international-mix, per-resident spillover-growth, and international-only feature sets are
included. The 2025 outputs are saved under `outputs/real/`.

This is an experimental supervised model, not the default ETI in `eti.py`. The file begins in Jan 2023, so it has only one chronological
pre-2025 training split with a complete year-on-year growth label; the 2023 months are the comparison period for the 2024 features and labels.
The 2025 result files had already been run and inspected before this model was added, so this evaluation is not a blind final test.

## Clusters and risk map (notebook 05; WBS 1.4.9, 1.5.4)

- **Clusters** (`clusters.py`): k-means on the four index components. k is chosen by silhouette among the k whose clusters are stable on bootstrap
  refits; the quality block says "weak: do not present these as distinct types" when silhouette is under 0.25. Barris that are not eligible or lack a
  component are assigned to the nearest centre but never move one. Cluster names are generated from the centroid by a fixed rule so they can be checked.
- **Risk map** (`riskmap.py`): colour = risk level among barris that are rated and **not already saturated** (top 10% Very high, next 15% High,
  next 25% Moderate, rest Low); *Already saturated* and *Not rated* are shown as their own neutral states, so Ciutat Vella is not repainted as the
  highest "risk". The cut points are a team decision (`riskmap.CUTS`).
- **Geometry is not shipped.** Download the barri boundaries (GeoJSON/shapefile/GeoPackage) from Open Data BCN, save as `data/public/barris.geojson`,
  and the notebook draws the real map; the loader finds the barri-code column by its usual names and refuses a file that does not contain exactly
  the 73 barris. Without the file it draws a clearly labelled schematic grid (so the code can be tested; do not show that grid as a map).
- Static PNG on purpose: risk R4 names static maps as the fallback to an interactive dashboard (1.5.5, not started).

## Recalculation and outlook (notebook 06; WBS 1.5.1, 1.5.2)

- **Recalculation** (`pipeline.recalculate`): the same recipe and fixed weights as the validation, on the last 12 months (Sep 2024 - Aug 2025, each month
  against the same month a year before); "already saturated" is judged on the whole period (Jan 2023 - Aug 2025). A test proves nothing dated after
  the window end can change it. There is no test period any more, so this result cannot be validated: its credibility is the Jan-Aug 2025 validation of the recipe.
- **Outlook** (`outlook.py`): per barri, a risk level for Sep 2025 - Aug 2026, an expected direction, the main drivers and a confidence.
  Built as a scenario read of the index, **not a forecast**: the Work Plan rules out visitor counts and says the outlook cannot be checked with the data.
  - *Direction* = ETI of Mar-Aug 2025 minus ETI of Sep 2024-Feb 2025, relative to the other barris (a barri can be "Easing" while its visitors still grow).
  - *Level* = risk level of `ETI + trend_weight x delta` (default `trend_weight = 1`: half of the linear trend persists; 0 = no change, 2 = full continuation).
  - *Drivers* = components (and recent acceleration) that contribute at least 0.25 z-units to the score.
  - *Confidence* = share of 195 scenarios (each month left out x each component left out x trend weight 0/1/2) that give the same level;
    High >= 80%, Medium >= 50%, else Low. It measures sensitivity to our choices and to single months, **not** the probability of saturation.
- **Read the objective-1 count with care.** "At risk" is the top 25% of the rated barris by rank, so ~14 barris are flagged whatever the data say and
  objective 1 (>= 5 outside Ciutat Vella) is nearly guaranteed by construction. The notebook also reports how many of them keep their level under the scenarios.
- **Not computed: the recommended action level** (Charter objective 3, WBS 1.5.7). It should combine level, direction and confidence.

## Daily event impact (exploratory addendum)

`event_impact.py` models daily unique visitors for every event date × barri. It compares the prediction with a seasonal ordinary-day baseline, then estimates citywide, direct-venue and mobility-linked associations. Historical event dates use day-ahead rolling fits; dates after the visitor-data cutoff use the full available history. Actual attendance is not a predictor. The script reports `international`, `no_regional` and `all_visitors` as fixed sensitivity variants, without choosing the best-performing one.

Run locally with the confidential files:

```powershell
python event_impact.py --variant all
python visualize_event_impact.py
```

Before any visitor or mobility data is read, the event runner checks every neighborhood label against the official names in `mobility_monthly_od_codemap.csv`. Any blank, generic or unmatched label stops the run and lists all affected event IDs, names, locations and dates. Predictions, coefficients and coverage go to `outputs/real/events/` (gitignored). `visualize_event_impact.py` reads those prediction files and writes PNG charts to `outputs/real/events/figures/`. Visitor sums with suppressed T5 cells are lower bounds and include segment completeness. The event CSV's schedule evidence and publication dates are included in the outputs. Interpretation limits, equations, charts and output columns are documented in [docs/EVENT_IMPACT.md](docs/EVENT_IMPACT.md); the estimates are associations, not causal effects.

## Not done yet

- **All tourism code is written from the PDF and has not met the real T1/T4 files** (column names, how `año`/`mes` are stored, how `NA` appears, what the
  barrio codes look like). `profile_telefonica.py` on the tourism zip will show it; the loader stops with an explicit message if the codes do not map.
- **Not started:** profile sheets (1.4.10, needs the clusters and a template agreed with Èric), zoning comparison (1.5.3, needs PEUAT and the
  tourist-flat register), dashboard (1.5.5), final notebook (1.5.6, will merge notebooks 05 and 06), final report and recommended action levels (1.5.7).

## Files

`spillover.py` spillover indicator · `tourism.py` T1/T4 loaders · `indicators.py` pressure, growth, mix · `eti.py` baseline, index, ranking ·
`validation.py` 2025 validation · `clusters.py` neighbourhood clusters · `outlook.py` direction, drivers and confidence · `riskmap.py` risk levels and map · `pipeline.py` the whole chain in one function · `codes.py` barrio-code matching (8/9 digits, name check) ·
`iteration3.py` + `run_iteration3.py` + `iteration3_config.json` Iteration 3 runner, decisions and profile sheets · `telefonica_io.py` streaming reader/aggregator · `profile_telefonica.py` structure-only profiler · `aggregate_mobility.py` zip → monthly table ·
`fixture.py` fake files in the real layout · `make_synthetic.py` synthetic mobility + tourism with a planted story · `test_*.py` tests ·
`weight_learning.py` constrained logistic weight fitting · `run_ml_validation.py` historical fit and 2025 evaluation ·
`experiments/proposal_experiments_*.py` fixed-weight proposal comparisons on 2023–24 and 2025 periods ·
`build_notebook.py`, `build_notebook_05.py` → `04_spillover_indicator.ipynb`, `05_index_and_validation.ipynb` (index, validation, clusters, map), `06_outlook_and_drivers.ipynb` via `build_notebook_06.py` (all executed on synthetic data) ·
`data/public/` real public population (Open Data BCN) · `outputs/synthetic/` sample outputs, **not real results**.

## Open decisions for the team / mentor

1. **How is "saturated" defined?** A per-resident ranking is size-biased: in the test the two largest planted areas (>50k residents) lose their slot to mid-size ones. Options: Oscar's visitor pressure (1.4.1) with an absolute-volume floor; Ciutat Vella plus a hand-validated list; or both. `pick_saturated(..., visitor_pressure=...)` and an explicit list both plug in.
2. **Residents vs visitors.** Now handled with the `origen` segment: Internacional + Nacional + Regional by default, `Residente` for a sensitivity
   run. Still open: a Regional/Nacional trip is a visitor, but not necessarily a tourist (day-trippers) - ask whether the mentor wants Internacional only.
3. **Censoring.** Flows under 15 are 0 *per day and per segment*, and the file is daily, so a monthly sum loses every small daily flow (more so when three
   segments are summed). `censoring_rate` reports the exposure per area; `n_pos` in the aggregate shows how many days a pair was above the threshold.
4. **Coverage vs ranking** (above): confirm with Oscar how the composite index treats saturated and tiny areas.

## Sanity checks on the real public population file

- 73 neighbourhoods × 3 years; residents 1,660,435 (2023) → 1,732,066 (2025), +4.3%.
- **Seven areas are below 5,000 residents** on 2025-01-01: Marina del Prat Vermell (2,876), la Clota (1,071), Can Peguera (2,170), Torre Baró (3,224), Vallbona (1,452), Baró de Viver (2,678), Vallvidrera (4,962). Montbau (5,343) and la Vall d'Hebron (5,990) are borderline.
- **Denominators move:** Marina del Prat Vermell +71% and la Clota +53% between 2023 and 2025; among larger areas el Barri Gòtic +14%. Per-resident ratios there partly reflect population change, not visitors.
- Neighbourhood **names differ between files** ("el Poble-sec" vs "el Poble Sec"): always join on the code.

## Next

1. Run the real-data steps above (1.3.1, 1.3.2) and fill the "Checked on real file" column of `docs/DATA_DICTIONARY_DRAFT.md`.
2. Weight check on 2023-2024 (`pipeline.run_weight_check`), then the 2025 validation (notebook 05), then notebook 06 with `MODE = "real"`.
3. Profile sheets (1.4.10), zoning comparison (1.5.3), dashboard (1.5.5, fallback = the static map), final notebook (1.5.6) and report (1.5.7).
