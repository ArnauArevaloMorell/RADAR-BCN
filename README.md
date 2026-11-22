# RADAR-BCN · Team 101C · code pack v0.5 (indicators, index, validation, clusters, map, outlook)

Start with `TEAM_HANDOFF.md` (who can do what now) and `docs/` (drafts of the data dictionary, methodology and PM inputs).
This file is the technical reference. Everything below is built and tested on synthetic data only unless it says otherwise.

## Status: what is verified and what is not

| | |
|---|---|
| Code runs end to end, 93/93 tests pass | **Yes**, on synthetic flows, on fake files in the *real* column layout, and on the real public population file |
| Pipeline recovers a planted signal | **Yes**: 7 of 8 planted emerging areas land in the top 10; Spearman 0.53 vs later growth (7 of the top 10 match, ~1.8 expected by chance) |
| Reads the real Telefónica files | **Written against the data dictionary (`Smart Steps -Challenge 2026.pdf`), not yet run on the real zips.** The zips (877 MB mobility, 9 MB tourism) are in the team Drive and are processed locally only (risk R10); run `profile_telefonica.py` and `aggregate_mobility.py` locally (below) |
| The idea works on real data | **Unknown.** The synthetic generator plants the answer, so recovery shows the code is right, not that spillover predicts anything in Barcelona. That is what 1.4.7 will test |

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
python -m pytest -q                      # 93 tests, ~40 s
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
`telefonica_io.py` streaming reader/aggregator · `profile_telefonica.py` structure-only profiler · `aggregate_mobility.py` zip → monthly table ·
`fixture.py` fake files in the real layout · `make_synthetic.py` synthetic mobility + tourism with a planted story · `test_*.py` tests ·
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
