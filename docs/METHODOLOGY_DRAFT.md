# Emerging Touristification Index · Methodology · DRAFT v0.1 (WBS 1.4.6, due 18/11/2026)

Matches the code in this pack (v0.5). Every parameter is listed in section 9 with its status. Nothing here is a result: results need the real-data run.

## 1. Question and unit

Which of Barcelona's 73 barris are on track to become saturated by tourism, so the City Council can act before problems appear (Rq1)?
Unit: barri (73) × month. Period: Jan 2023 – Aug 2025. Index = a relative score: each barri is compared with the others.

## 2. Inputs

Tourism T4 (unique visitors, barri × month × origen × tipo_visitante) and T1 (same, municipality level); mobility M1 (daily trips, barri → barri, by
visitor segment) aggregated to months; population by barri (Open Data BCN). Rules from the data dictionary are enforced: NA (<15) is never zero, unique
visitors are never summed across days or barris, trips and visitors are never mixed (`docs/DATA_DICTIONARY_DRAFT.md`).

## 3. Indicators

Notation: *j* barri, *m* month, *m−12* the same month a year earlier, *W* the window of months. All year-on-year comparisons use the same month of the
previous year, which removes most of the seasonal effect.

| Indicator (WBS) | Definition | Notes |
|---|---|---|
| **Visitor pressure** (1.4.1) | P(j,m) = unique visitors(j,m) / residents(j). Visitors(j,m) = sum of the disjoint T4 segments of barri *j* in month *m* (NA skipped). Window value = mean of P over *W*. Enters the index as the robust z-score of **log** of that mean | Never summed over months or barris. Residents = latest register year ≤ the month's year |
| **Growth** (1.4.2) | g(j,m) = ln P(j,m)/P(j,m−12) − ln C(m)/C(m−12), where C = city pressure from T1. Window value = mean over *W* | Needs both months with ≥ 60% of the 5 possible segments. If T1 is unusable the benchmark falls back to the median barri and the output says so |
| **Visitor mix** (1.4.3) | Two parts, each relative to the city: change in international share and change in tourist share (percentage points) versus the same month a year earlier. Mix z = mean of the two z-scores, defined only if both parts exist | Shares are taken over all visitors of the barri-month: international share = Internacional / all, tourist share = Turistas / all. Tourists exist only among Internacional and Nacional (Regional visitors are day-trippers by definition) |
| **Spillover** (1.4.4) | For destination *j*: share of inbound visitor trips that start in a saturated barri (set *S*, section 4), change in that share versus the same month a year earlier (pp), minus the same change for all non-saturated barris pooled. Window value = mean over *W* | Mobility visitors only (Internacional, Nacional, Regional); trips from *j* to itself are not in the data |

**Robust z-score.** z = (x − median) / (1.4826 · MAD), with median and MAD taken over the *eligible* barris, computed for every barri that has data.
**Eligible** for ranking: ≥ 5,000 residents (R9), ≥ 4 valid months in *W*, mean segment completeness ≥ 60%; for spillover also censoring ≤ 50% and not in *S*.

## 4. Saturated set *S*

Top 10 barris by mean visitor pressure over a **reference period** that ends before the validation test starts (2023–2024 for the validation; the whole period for the recalculation), among barris with ≥ 5,000 residents. Size bias: a per-resident ranking favours small barris; the team should confirm this definition (open decision).

## 5. Index and baseline

- **ETI(j) = Σ w_k z_k(j) / Σ w_k** over the components available, with equal weights *w* = 1 fixed before any 2025 data was looked at. A barri gets an index if at least 3 of the 4 components exist (this is how the index covers ≥ 95% of barris, objective 4).
- **Two rankings:** `eti_rank_all` (all eligible barris, pressure included) and `eti_emerging_rank` (eligible and not in *S*). The baseline is compared with the first; "emerging" lists (objectives 1–2) use the second.
- **Baseline (1.4.5):** rank by current visitor pressure (window mean per resident), the simplest thing a city council would do.
- **Variants** (drop pressure; growth only; mix only; spillover only) are reported to show what each component adds. They are never used to choose weights on 2025.

## 6. Validation protocol (1.4.7)

| Element | Choice |
|---|---|
| Training data | Everything dated ≤ Dec 2024: indicator window = 2024 against 2023; *S* from 2023–2024. A test rewrites all 2025 values and checks the index is unchanged |
| Test | Jan–Aug 2025 against the same months of 2024 |
| Truth ("real growth") | Mean relative year-on-year log growth of visitor pressure over the test months (same definition as growth, applied to the test months) |
| Hit | Relative growth in the **top quartile** of the barris with an index and a measurable truth (team decision; also reported for top tercile and above-city) |
| Metric | precision@k = share of the top *k* that are hits, for k = 5, 10, 15. Critical objective 5: index precision@10 > baseline precision@10 |
| Context | Chance level (expected hits in a random top *k*), hypergeometric p-value against **random** (not index vs baseline), Spearman against growth |
| Weight check (FUR R2) | The same procedure shifted back one year (train Jan–Jun 2024, test Jul–Dec 2024, *S* from 2023) to test weightings **before** the 2025 validation |

Limits to state: 8 months, about 60 eligible barris, k = 10 (one hit = 10 points); the truth shares its definition with the growth indicator.

## 7. Clusters (1.4.9) and risk levels (1.5.4)

- **Clusters:** k-means on the four standardised z-scores of the eligible barris. *k* from 3–7 by silhouette, only among *k* whose clusters are stable (mean adjusted Rand index ≥ 0.6 over 30 bootstrap refits). Silhouette < 0.25 is reported as "weak: do not present as distinct types". Other barris are assigned to the nearest centre without moving it. Names are generated from the centroid (components with |mean z| ≥ 0.5, largest first, at most 3).
- **Risk levels:** among rated, non-saturated barris ranked by ETI, cumulative cuts 10% / 25% / 50% → Very high / High / Moderate / Low. Two non-risk states are shown separately: *Already saturated* and *Not rated*. Levels are relative (rank-based), not absolute thresholds.

## 8. Recalculation and outlook (1.5.1, 1.5.2)

- **Recalculation:** the same recipe and weights on the last 12 months (Sep 2024 – Aug 2025 against the year before); *S* from the whole period. It cannot be validated (no test period); its credibility is the validation of the recipe.
- **Outlook for Sep 2025 – Aug 2026:** a scenario reading, not a forecast (the Work Plan excludes visitor counts and says the outlook cannot be checked).
  - *Direction:* delta = ETI(Mar–Aug 2025) − ETI(Sep 2024–Feb 2025), relative to the other barris. Rising / Stable / Easing, with a dead band of 0.5 × the robust spread of delta.
  - *Level:* risk level of ETI + trend weight × delta (default 1.0: half of the linear trend persists; 0 = no change, 2 = full continuation).
  - *Drivers:* components (and recent acceleration) contributing ≥ 0.25 z-units to the score.
  - *Confidence:* share of 195 scenarios (each month of the window left out × each component left out × trend weight 0/1/2) that give the same level. High ≥ 80%, Medium ≥ 50%, else Low. A measure of sensitivity to our choices, not a probability of saturation.
  - Held fixed in every scenario: *S* and the benchmark. Not covered: data errors, regime changes after Aug 2025.

## 9. Parameters

| Parameter | Value | Where | Status |
|---|---|---|---|
| Minimum residents | 5,000 | `spillover.DEFAULT_MIN_POP` | Risk R9 mitigation |
| Minimum segment completeness | 60% (3 of 5) | `indicators.MIN_COMPLETENESS` | Convention |
| Minimum valid months | 4 | `indicators.MIN_MONTHS` | Convention |
| Maximum spillover censoring | 50% | `eti.assemble`, `spillover.summarise` | Convention |
| Components needed for an index | 3 of 4 | `eti.composite` | Convention |
| Weights | equal (1,1,1,1) | `eti.DEFAULT_WEIGHTS` | **Team decision**, fixed before 2025 |
| Size of *S* | 10 | `pipeline.run(k_saturated)` | **Team decision** |
| Hit rule | top quartile | `validation.hit_flags` | **Team decision** (agree with mentor before the real result) |
| k for the critical objective | 10 | Charter objective 5 | Fixed by the Charter |
| Risk-level cuts | 10 / 25 / 50% | `riskmap.CUTS` | **Team decision** |
| Cluster range, stability, weak silhouette | k 3–7, ARI ≥ 0.6, < 0.25 | `clusters.py` | Convention |
| Outlook: trend weight, dead band, driver minimum, confidence cuts | 1.0, 0.5, 0.25, 80% / 50% | `outlook.py` | **Team decision** |

## 10. What this method does not do

It does not forecast visitor numbers, evaluate policies, study housing, or use data below barri and month level (Work Plan, out of scope). It does not say that
a barri *will* saturate: it ranks barris by how closely their recent pattern resembles the early signs of saturation, and tests, on 8 months of 2025, whether that ranking beat a simple baseline.
