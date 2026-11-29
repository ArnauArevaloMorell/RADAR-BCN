# Data dictionary · DRAFT v0.1 (WBS 1.3.3, due 08/11/2026)

**Source:** `Smart Steps -Challenge 2026.pdf` (Telefónica Tech, 15/09/2026) and the public population register (Open Data BCN).
**Status:** written from the PDF. The column **"Checked on real file"** is empty on purpose: it is filled by whoever runs
`profile_telefonica.py` on the real zips (Oriol, WBS 1.3.1). Until then nothing here is verified against the data.
Period of all tables: January 2023 – August 2025 (32 months).

## 1. Rules that apply to every table (Telefónica's "keys to read the data")

| Rule | Consequence for the project | Enforced in |
|---|---|---|
| Trips ≠ visitors: mobility counts trips (one person, many trips); tourism counts unique people | Never mix the two in one ratio without saying so | `spillover.py` (trips), `indicators.py` (visitors) |
| Unique visitors are not additive: days do not add up to a month, barris do not add up to the municipality | City total comes from T1, never from summing barris; pressure is averaged over months, not summed | `shared/tourism.py`, `indicators.py` |
| `origen` is a visitor **segment** (Internacional, Nacional, Regional, Residente), not where the trip starts | Visitor mix and the visitor/resident split use it | `shared/telefonica_io.py` |
| Turista = lives outside the province **and** stayed at least one night; Excursionista = all other visitors; Regional visitors are always Excursionistas | Tourists exist only among Internacional and Nacional, so a barri-month has at most 5 segments (not 6); tourist share is taken over all visitors | `shared/tourism.py` (`EXPECTED_SEGMENTS = 5`) |
| Privacy threshold 15: trips < 15 appear as 0; tourism segments < 15 people appear as NA | 0 in mobility means "under 15", not "none"; NA in tourism is never turned into 0 or imputed | `shared/telefonica_io.py`, `shared/tourism.py` |
| Not included: trips within the same barri or municipality; overnight stays below municipality level | No within-barri flows; overnight data (T3) is not used | – |

## 2. Mobility tables (daily, origin → destination, by visitor segment)

Common fields: `day`, `day_of_the_week`, `month` (1–12, **no year**: the year comes from `day`), `origen`, `viajes`.

| ID | Table | Geography | Specific fields | Used? | Checked on real file |
|---|---|---|---|---|---|
| M1 | Movilidad entre barrios | barrio → barrio (Barcelona) | `municipio_origen/_name` (e.g. 08019 Barcelona), `barrio_origen`, `barrio_origen_name`, `municipio_destino/_name`, `barrio_destino`, `barrio_destino_name` | **Yes**: spillover indicator (trips from saturated barris) | |
| M2 | Movilidad entre municipios | municipio → municipio (province) | `municipio_origen/_name`, `municipio_destino/_name` | No | |
| M3 | Movilidad entre barrios y municipios | barrio ↔ municipio | as M1, with `-` in barrio fields for municipalities other than Barcelona | No (possible extension: visitors arriving from outside) | |

`viajes`: total trips from that origin to that destination that day, for that segment; **values under 15 are recorded as 0**.
Because the file is daily and the threshold applies per day and per segment, a monthly sum under-counts small flows (see section 5).

## 3. Tourism tables (unique visitors present in an area)

Common fields: `año` and `mes` (YYYYMM; the PDF writes these inconsistently, so the loader accepts both YYYYMM and year + month 1–12), `cod_municipio`, `desc_municipio`, `visitantes`.

| ID | File | Grain | Breakdown | Used? | Checked on real file |
|---|---|---|---|---|---|
| T1 | `visitantes_unicos_municipio_yearmon` | municipality × month | `origen` × `tipo_visitante` | **Yes**: city benchmark for growth and mix | |
| T2 | `visitantes_unicos_municipio_date_dt` | municipality × day | `origen` × `tipo_visitante` | No (events, weekdays) | |
| T3 | `pernoctaciones_semana` | municipality × week | `origen` (Internacional, Nacional only), nights, visitors | No | |
| T4 | `visitantes_unicos_barrio_yearmon` | barrio × month | `cod_barrio`, `origen` × `tipo_visitante` (**no barrio name**) | **Yes**: visitor pressure, growth, mix | |
| T5 | `visitantes_unicos_barrio_date_dt` | barrio × day | as T4, per day | No (possible: seasonality) | |
| T6 | `visitantes_regionales_barrio_yearmon` | barrio × month | `cod_municipio_residencia`, `municipio_residencia` (Excursionista only) | No | |
| T7 | `visitantes_nacionales_barrio_yearmon` | barrio × month | `provincia_residencia`, `tipo_visitante` | No | |
| T8 | `visitantes_internacionales_barrio_yearmon` | barrio × month | `pais_Residencia`, `tipo_visitante` | No (possible: nationality mix for profile sheets) | |
| T9 | `visitantes_sociodemografico_barrio_yearmon` | barrio × month | `origen`, `tipo_visitante`, `genero` (f/m), `edad` (18-29 … 70-99), `nivel_renta` (Bajo, Medio, Medio-Alto, Alto) | No (possible: visitor profile in profile sheets) | |

NA in `visitantes` = a segment under 15 people (suppressed, not zero). Variables marked "not additive" in the PDF are all unique-visitor counts.

## 4. Public data

| Table | Source | Fields used | Notes |
|---|---|---|---|
| Population by barri 2023–2025 | Open Data BCN (padró) | `neighbourhood_code`, `neighbourhood_name`, `year`, `resident_population` | 73 barris × 3 years; 1,660,435 residents (2023) → 1,732,066 (2025). A month uses the latest register year ≤ its year. Seven barris are under 5,000 residents on 2025-01-01 and are never ranked (risk R9) |
| Barri boundaries | Open Data BCN | geometry and code | Needed for the real risk map; save as `data/public/barris.geojson` (not shipped) |
| PEUAT zoning, tourist-flat register | Open Data BCN | – | Only for the zoning comparison (1.5.3); availability to be checked |

## 5. Cleaning decisions (what the code does and why)

| # | Decision | Reason | Code |
|---|---|---|---|
| 1 | Barrio codes are normalised to 9 digits (`80190101` → `080190101`) | The files mix 8 and 9 digits (risk R3) | `codes.normalise_code` |
| 2 | The 4 digits after `08019` are undocumented. Two readings fit the PDF examples (district + sequence in district; district + official barri number). The code tests both against the barri **names** in M1 and picks the one that reproduces them; it stops if neither does or fewer than 95% of the 73 barris are covered | Wrong mapping would silently mix barris | `codes.build_code_map`, `data_prep/aggregate_mobility.py` |
| 3 | A raw code whose names point to different official barris is not name-mapped and is reported | Avoid a wrong match | `shared/codes.py` |
| 4 | Tourism T4 has codes but no names; it reuses the code map built from M1 | Only way to join without names | `tourism.load_barrio_month` |
| 5 | Daily mobility is aggregated to month × segment × origin × destination; the year is taken from `day` | `month` has no year | `telefonica_io.aggregate_mobility` |
| 6 | Mobility counts Internacional + Nacional + Regional by default; `Residente` only for a sensitivity run | The indicator is about visitors | `telefonica_io.SEGMENTS_VISITOR` |
| 7 | NA stays NaN; only the disjoint segments of one barri and one month are added; `completeness` = non-NA segments / 5; months below 60% are not compared | NA is a lower bound, not zero | `tourism.segment_totals`, `indicators.py` |
| 8 | City-level figures come from T1 | A true municipality count, not a sum of barris | `indicators.city_pressure_table` |
| 9 | Growth and mix compare a month with the **same month a year earlier** | Removes most seasonality | `indicators.yoy_table` |
| 10 | Joins use codes, never names | Names differ between files | everywhere |

## 6. Known limits of the data (for the report)

- **Censoring in mobility:** flows under 15 per day and segment are 0, so monthly sums lose small flows; `censoring_rate` reports the exposure per barri and heavily censored barris get no spillover value.
- **Suppression in tourism:** small barris lose segments to NA, so their visitor counts are lower bounds.
- **Population denominators change:** per-resident ratios in barris with fast population change (Marina del Prat Vermell +71%, la Clota +53% between 2023 and 2025) partly reflect residents, not visitors.
- **Eight months of 2025** limit the validation; the Sep 2025 – Aug 2026 outlook cannot be validated.
- **Representativeness** of Telefónica's data across barris and the origin/tourist classification are assumptions of the project (Work Plan).

## 7. Inconsistencies in the PDF to raise with the mentor

1. The mobility section announces "4 files" and the tourism section "8 files" (and later "4 files" for the time range) but lists 3 and 9; the table guide uses M1–M3 and T1–T9.
2. T1/T4 define Turista as one night "in the municipality"; T2/T5 as one night "in the month to which the day belongs". The two are not the same measure.
3. The barrio-code format is shown with 8 digits in the examples (`80190101`) while the municipality code has 5 (`08019`).
4. The sociodemographic table header text says "internacionales" although the table covers all origins.
5. T4 and T5 give no barri name, so code matching depends on M1.

## 8. To fill in after the real run

Rows read per file · months present and missing · barris matched (of 73) and the code scheme chosen · share of NA per table · share of zero-trip rows ·
barri-months with all 5 segments · date format found · anything that differed from this draft. Source: `profile_report.txt`, `*_quality.txt`, data-quality block of notebook 05.
