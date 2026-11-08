# Inputs for Víctor · PSR #1 (due 08/11), FUR and PWP updates (15/11), PSR #2 (22/11)

Facts below come from the code pack and from Work Plan v0.3 and Follow-up Register v0.3. Items marked **[TEAM TO CONFIRM]** are things the code cannot know
(who did what, hours, whether the real data has been processed). Do not write them as facts until someone has confirmed them.

## 1. Progress facts for PSR #1 (end of Iteration 2: data validation, cleaning, integration, dictionary)

| WBS | Item | Evidence available | Status to report |
|---|---|---|---|
| 1.3.1 | Data access and validation (due 30/10) | Profiler `profile_telefonica.py` and aggregator `aggregate_mobility.py` written and tested on fake files in the real layout; code-matching module with the R3 check | Tooling ready. **[TEAM TO CONFIRM]** whether it has been run on the real zips and what it found |
| 1.3.2 | Data cleaning and integration (due 06/11) | Loaders for M1, T1, T4; rules for NA, <15 censoring, disjoint segments, population denominators enforced and tested | Code ready. **[TEAM TO CONFIRM]** whether the integrated dataset exists from real data. If not, **R4's trigger ("1.3.2 not finished by 06/11") has fired** |
| 1.3.3 | Data dictionary (due 08/11) | `docs/DATA_DICTIONARY_DRAFT.md`, written from the Telefónica PDF, with the real-file verification column still open | Draft ready; becomes final once Oriol fills the verification column |
| 1.4.x | Indicators, index, baseline, validation, clusters (due 13–22/11) | Implemented ahead of schedule and tested on synthetic data (93 tests) | Built, **not yet run on real data**. Say "ahead of schedule in code, pending real-data run", never "completed" |

What the PSR can truthfully say about results: none yet. The synthetic outputs prove the code only.

## 2. Risks: status against Follow-up Register v0.3

| Risk | What the code pack changes | Suggested FUR action |
|---|---|---|
| R1 (short data) | The outlook is built as direction + level + confidence with scenario ranges (rank 10th–90th percentile), which matches the contingency "present the outlook only as a direction with wide ranges" | Note that the contingency is already the design; keep Open |
| R2 (baseline may already perform well) | `run_weight_check` tests the weightings on 2023–2024 only (train Jan–Jun 2024, test Jul–Dec 2024), which is the preventive action promised in the FUR | Mark the preventive action "implemented, to run on real data before 20/11" |
| R3 (code formats) | `codes.py` normalises 8/9 digits, tests two readings of the 4 undocumented digits against names, writes a code map, refuses to continue below 95% coverage | Keep Open until run on real files. Trigger "merge errors in first pipeline test" is checked automatically |
| R4 (schedule, dashboard) | Static risk map already built; dashboard (1.5.5) not started | If 1.3.2 is late, apply the contingency: static maps instead of the dashboard |
| R9 (tiny populations) | Barris under 5,000 residents are never ranked, and three of the four index components (growth, mix, spillover) are relative changes rather than absolute ratios; pressure is the fourth, entered as a log z-score. Seven barris are below the threshold | Residual ratings can be lowered once real data confirms it |
| R10 (confidentiality) | `.gitignore` excludes `data/telefonica/` and `outputs/real/`; the handoff pack contains no real data | Keep Open; remind everyone before sharing the pack |

**Candidate new risks** (from what was learned while building; check they are not already covered before adding):

- *Barrio code scheme undocumented.* Condition: the 4 digits after 08019 have no documentation. Event: wrong mapping silently mixes barris. Response: name check in `codes.py`; ask the mentor to confirm the scheme.
- *Tourism file layout unverified.* Condition: T1/T4 loaders were written from the PDF only. Event: a column or NA format differs. Response: run the profiler first; adapt `tourism.py`.
- *Validation can only be weak evidence.* Condition: 8 months, about 60 eligible barris, k = 10. Event: index and baseline differ by 1–2 hits, which is noise. Response: report precision with chance level, sensitivity to the hit rule, and the number of hits, never a bare percentage.
- *Synthetic success mistaken for real success.* Response: all synthetic outputs are labelled; reports quote only "pipeline built and tested".

**Candidate issue** (for the Issues table): the raw mobility zip (about 880 MB) cannot be read from outside a team member's computer, so the real-data run must happen locally. Response: local run (step 1 of the handoff).

**Candidate decisions to log** (Decisions/Changes): equal weights fixed before 2025; hit rule = top quartile (to be agreed with the mentor); risk-level cuts 10/25/50%; saturated set = top 10 by pressure over the reference period; Internacional + Nacional + Regional as visitors in mobility.

## 3. Success-criteria table for the PSR and the demo

| Objective (Work Plan §1.2) | Where it is checked in the code | Real-data result |
|---|---|---|
| 1. ≥ 5 emerging barris outside Ciutat Vella (04/12) | `outlook.objectives`, `validation` objective 1 | Pending. Rank-based, near-automatic; the robust count is the meaningful one |
| 2. ≥ 3 validated flagged barris not in the 2024 top-10 pressure (20/11) | `validation.evaluate` objective 2 | Pending |
| 3. Recommended action level for every at-risk barri (04/12) | Not computed; needs level, direction and confidence together | Not started |
| 4. Index for ≥ 95% of barris (13/11) | `eti.coverage` | Pending (100% on synthetic data) |
| 5. Critical: index precision@10 > baseline (20/11) | `validation.evaluate` objective 5 | **Pending: the decisive test, needs the real run** |
| 6. Outlook and map or dashboard (27/11) | `outlook.py`, `riskmap.py` | Code built; map needs the barri boundaries file |
| 9. A person outside the team can run it end to end | Quick start in `TEAM_HANDOFF.md`; 93 tests; fake-data dry run | Test it: someone who did not write it runs the quick start |

## 4. Consistency checks before submitting (the PSC marks integration between documents)

- **RACI vs WBS.** In the text of Work Plan v0.3 I read, the RACI rows for several items name a different Responsible person than the WBS and the roles table (for example 1.4.4, 1.4.9, 1.4.10, 1.5.4, 1.5.5, 1.5.7, 1.2.4, 1.3.3). This may be an artefact of how the table was extracted; open the original and check.
- The Smart Steps PDF says it covers "4 mobility files" and "8 tourism files" but lists 3 and 9 (T1–T9). The Work Plan should cite the tables by their IDs (M1–M3, T1–T9).
- Notebook names follow the two-digit prefix rule: 04–06 exist; 01–03 are free for data validation, cleaning and dictionary notebooks if wanted (today these steps are command-line scripts).
- Tag the repository `iteration-2` for what exists now, as the configuration plan says.

## 5. Next steps to list in PSR #1 (dates from the Work Plan)

1. Run the profiler and aggregator on the real data and record the data-quality figures (Oriol). **[TEAM TO CONFIRM date]**
2. Weight check on 2023–2024, then the 2025 validation (Pol), by 20/11.
3. Agree the hit rule and the saturated-set definition with the mentor at the 10/11 session.
4. Download the barri boundaries (Open Data BCN) and check PEUAT and flat-register availability for 1.5.3.
5. Profile-sheet template (Èric) once the clusters are computed on real data.

## 6. Lessons learned worth adding (FUR, Lessons learned)

- Write the pipeline against the data dictionary and test it on fake files in the real layout while waiting for data access; it cut the real-data step to "run three commands".
- Fix every definition that decides success (what counts as growth, the weights, the baseline) before looking at real results; the code enforces it for 2025.
- Label synthetic outputs as synthetic everywhere; a synthetic generator that plants the answer will always "succeed".
