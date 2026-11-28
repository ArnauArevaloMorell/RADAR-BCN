# RADAR-BCN · Team 101C · Handoff pack (code v0.6, 11/11/2026)

> **Now (28/11):** `main` is the only branch. Next step is `python run_decision.py` on the real data, see `RUN_REAL_DATA.md`.
>
> **Iteration 3:** `python run_iteration3.py` runs everything (indicators, index, weight check, 2025 validation, sensitivity, ranking, clusters, map, profile sheets). It stops before the 2025 validation until the decisions in `iteration3_config.json` are confirmed. See README, "Iteration 3: one command".

**What this is.** All the project code written so far, plus drafts of the documents that depend on it. Everything runs end to end
and is tested (122 tests), **but only on synthetic data and on fake files in the real layout. Nothing has been run on the real Telefónica
zips yet.** So every number in `outputs/synthetic/` is fake: it proves the code works, not that the idea works in Barcelona.

| | Status |
|---|---|
| Data loading, code matching, indicators, index, baseline, 2025 validation, clusters, risk map, recalculation, outlook | **Built and tested** on synthetic data |
| Reading the real Telefónica zips (mobility M1, tourism T1/T4) | **Written from the data dictionary PDF, never run on the real files.** Step 1 below does that |
| Does the index beat the baseline on real 2025 data? | **Unknown.** Critical objective 5 is not answered until step 1 is done |
| Profile sheets, zoning comparison, dashboard, final notebook, final report, recommended actions | **Not started** |

## Rules

1. **Confidentiality (risk R10).** Never put the Telefónica zips, anything in `data/telefonica/` or `outputs/real/` on GitHub, chat or email. This pack contains none (checked); `.gitignore` excludes them, and only `outputs/synthetic/` may be committed.
   **Clear a notebook's outputs before committing it** if it was ever run in real mode (`jupyter nbconvert --clear-output --inplace X.ipynb`): saved output carries results and local paths. `test_confidentiality.py` fails if a committed notebook still has them.
2. **Do not quote synthetic numbers** in any report as findings. Quote only that the pipeline is built and tested.
3. **Naming.** Use the Team101C.Name.vX.Y convention for anything you put in Drive (this file: `Team101C.RadarBcnCode.v0.5.zip`). Keep the version in the file name equal to the one inside the document.
4. **Join on codes, never on names** (names differ between files, e.g. "el Poble-sec" vs "el Poble Sec").

## Quick start (any laptop, ~5 minutes)

```
pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest nbformat nbconvert ipykernel
python -m pytest -q                                                                    # 158 tests, ~2 min
jupyter nbconvert --to notebook --execute --inplace 05_index_and_validation.ipynb      # index, validation, clusters, map (synthetic)
jupyter nbconvert --to notebook --execute --inplace 06_outlook_and_drivers.ipynb       # recalculation + outlook (synthetic)
```

## Step 1 · Run it on the real data (Oriol, WBS 1.3.1 and 1.3.2; locally only)

1. `python profile_telefonica.py PATH_TO_MOBILITY PATH_TO_TOURISM_ZIP --out profile_report.txt`
   prints **structure only** (header, delimiter, date format, code lengths, categories, whether barrio codes match the names). No counts. Send this report to Arnau so the loaders can be adapted if a file differs from the PDF.
   The mobility data come as a folder with one sub-folder per month (`2023-01` ... `2025-08`), each holding three files: `movilidad_barrios_*` (barrio to barrio, the one the spillover indicator needs), `movilidad_mun_barrios_*` and `movilidad_municipios_*`. Give the folder (or its zip) as PATH_TO_MOBILITY; the profile then shows the first and last file of each kind (`--all-files` for every file).
2. `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv` reads every barrio-to-barrio file (all 32 months), adds them up (~1-2 GB RAM, a few minutes) and writes four small files. It stops if fewer than 95% of the 73 barris can be matched (risk R3). `--member movilidad_barrios_` restricts it to files whose name contains that text.
3. Put the tourism zip in `data/telefonica/`. In notebooks 05 and 06 set `MODE = "real"` and run top to bottom. Outputs go to `outputs/real/` (confidential).
4. Read the data-quality block at the top of notebook 05 first, and copy its figures into the data dictionary (`docs/DATA_DICTIONARY_DRAFT.md`, column "Checked on real file").

## Who can do what now

| Member | Work packages (Work Plan v0.3) | Ready in this pack | What you can write today | Do not claim yet |
|---|---|---|---|---|
| **Víctor** (PM) | PWP, SM, FUR, PSRs, checklists, demos | `docs/PM_INPUTS.md`: facts and wording for PSR #1 (due **08/11**), FUR entries, objective status table | PSR #1 progress/risks/next steps; FUR update; demo outline | That the real data is cleaned, or any result on the real data |
| **Oriol** | 1.3.1, 1.3.2, 1.5.3, 1.5.6 | `profile_telefonica.py`, `aggregate_mobility.py`, `codes.py`, `tourism.py`, `telefonica_io.py`; tests with fake files in the real layout | Run step 1; fill "Checked on real file" in the data dictionary; zoning comparison if PEUAT/flat register exist (not started) | That code matching works on the real files before you have run it |
| **Oscar** | 1.4.1, 1.4.2, 1.4.6, 1.4.8 | `indicators.py` (pressure, growth), `eti.py` (index, rankings), `docs/METHODOLOGY_DRAFT.md` | The methodology document (complete draft of formulas and parameters; check it against your own intent) | A real ranking |
| **Pol** | 1.4.3, 1.4.5, 1.4.7, 1.5.1, 1.5.2 | `indicators.py` (mix), `validation.py`, `pipeline.py` (`run`, `run_weight_check`, `recalculate`), `outlook.py`, notebooks 05–06 | The validation protocol and the outlook method sections; run the 2023–2024 weight check (FUR R2) on real data **before** the 2025 validation | That the index beats the baseline |
| **Arnau** | 1.4.4, 1.4.9, 1.5.4, 1.5.5 | `spillover.py`, `clusters.py`, `riskmap.py`, notebook 04 | Method text for spillover, clusters and the map; download the barri boundaries for the real map (below) | A real cluster solution; a dashboard (not started; R4 fallback is the static map) |
| **Èric** | 1.3.3, 1.4.10, 1.5.7, SM updates | `docs/DATA_DICTIONARY_DRAFT.md` (due **08/11**), `docs/METHODOLOGY_DRAFT.md`, outputs tables as profile-sheet inputs | Data dictionary (from the PDF, with the verification column open); the report skeleton; profile-sheet template | Any barri name as "at risk"; recommended actions (need real results) |

## Wording that is true today

- "The pipeline for the Emerging Touristification Index is implemented and tested on synthetic data and on fake files in the real file layout (122 automated tests); it has not yet been run on the Telefónica files."
- "The index uses four indicators (visitor pressure, growth, visitor mix, spillover), equal weights fixed in advance, robust z-scores, and is compared with a baseline that ranks by current visitor pressure."
- "The 2025 validation uses data up to December 2024 only; an automated test rewrites all 2025 data and checks the index does not change."
- "The outlook for Sep 2025 – Aug 2026 is a scenario reading of the index, not a forecast, and it cannot be validated with the available data (Work Plan, out of scope)."

## Decisions the team must take (defaults are in the code so it runs; none is in the Work Plan)

| # | Decision | Default | Who / when |
|---|---|---|---|
| 1 | What counts as "real 2025 growth" (a hit) | top quartile of relative growth; results are always shown for top tercile and above-city too | Pol with the mentor, **before** reading the real result |
| 2 | Weights | equal; variants are reported, never selected on 2025. FUR R2 promises a weighting test on 2023–2024: `run_weight_check` does it | Pol/Oscar, before the 2025 validation |
| 3 | How "saturated" is defined | top 10 by visitor pressure over the reference period (size-biased) | Oscar/Arnau |
| 4 | Visitors in mobility | Internacional + Nacional + Regional; `Residente` only as a sensitivity run | Mentor: Internacional only? |
| 5 | Risk-level cuts | top 10% Very high, next 15% High, next 25% Moderate, rest Low (`riskmap.CUTS`) | Oscar/Arnau |
| 6 | Outlook: trend weight, "Stable" band, confidence cuts | 1.0, 0.5 × spread, 80% / 50% | Pol |
| 7 | "At risk" | outlook level Very high or High (top 25% of rated, non-saturated barris) | Team; it is rank-based, see caveat |
| 8 | Real map | needs the barri boundaries from Open Data BCN saved as `data/public/barris.geojson`; without it the notebook draws a labelled grid, which is not a map | Arnau |

## Known limits (say them in the report)

- 8 months of 2025, about 60 eligible barris, k = 10: one hit moves precision by 10 points; a 1–2 hit gap between index and baseline is noise.
- The truth (2025 growth) is built from the same visitor-pressure measure as one input, so a growth-only variant looks good by construction; the question is what the other components add.
- Objective 1 (≥ 5 emerging barris outside Ciutat Vella) is close to guaranteed by construction because "at risk" is a rank cut; the notebook also reports how many keep their level across scenarios.
- Per-resident ratios move with the denominator: Marina del Prat Vermell +71% residents 2023→2025. Seven barris are below 5,000 residents and are never ranked (R9).
- The four digits after `08019` in barrio codes are undocumented; `codes.py` tests two readings against the names and stops if neither fits.

## File map

`telefonica_io.py` zip/csv streaming reader · `codes.py` barrio codes · `tourism.py` T1/T4 loaders · `spillover.py` 1.4.4 · `indicators.py` 1.4.1–1.4.3 ·
`eti.py` index and rankings · `validation.py` 1.4.7 · `pipeline.py` run, weight check, recalculate · `clusters.py` 1.4.9 · `riskmap.py` 1.5.4 · `outlook.py` 1.5.2 ·
`fixture.py`, `make_synthetic.py` fake data · `build_notebook*.py` rebuild the notebooks · `test_*.py` · `docs/` drafts · `outputs/synthetic/` FAKE sample outputs (see its README).
