# Data dictionary

**Sources:** `Smart Steps -Challenge 2026.pdf` (Telefónica Tech, 15/09/2026), Open Data BCN, and the event sources listed
in `data/public/`. Period of the Telefónica data: January 2023 – August 2025 (32 months).
**Status:** final. Every table marked "used" was read from the real Telefónica files (run of 28/11/2026): 32 of 32 months
present and 73 of 73 barris matched. Only structure is described here, never counts (risk R10).

## 1. Rules that apply to every Telefónica table

| Rule | Consequence for the project | Enforced in |
|---|---|---|
| Trips ≠ visitors: mobility counts trips (one person, many trips); tourism counts unique people | Visitors (tourism) and residents (mobility trips) are never mixed in one ratio; each group is read against its own average day | `shared/tourism.py`, `people/model.py` |
| Unique visitors are not additive: barris do not add up to the city | The city series comes from T2, never from summing barris | `shared/tourism.py` |
| `origen` is a visitor **segment** (Internacional, Nacional, Regional, Residente), not where the trip starts | Visitor groups (international, national, regional commuters, overnight tourists) and residents come from it | `shared/periods.py` (`filter_visitors`), `people/model.py` |
| Turista = lives outside the province **and** stayed at least one night; Excursionista = everyone else; Regional visitors are always Excursionistas | At most 5 segments per barri and day (not 6) | `shared/tourism.py` (`EXPECTED_SEGMENTS = 5`) |
| Privacy threshold 15: trips < 15 appear as 0; tourism segments < 15 people appear as NA | 0 in mobility means "under 15", not "none"; NA in tourism is never turned into 0 or imputed | `shared/telefonica_io.py`, `shared/tourism.py` |
| Not included: trips within the same barri | Residents are seen only when they go to another barri | `people/model.py` (`trip_panels`) |

## 2. Telefónica tables

| ID | Table | Grain | Used? | Checked on real file |
|---|---|---|---|---|
| **T5** | `visitantes_unicos_barrio_date_dt` | barri × day, `origen` × `tipo_visitante` (no barri name) | **Yes**: the core of everything (forecast, events, people) | Yes |
| **T2** | `visitantes_unicos_municipio_date_dt` | Barcelona × day, `origen` × `tipo_visitante` | **Yes**: the city series | Yes |
| **M1** | Movilidad entre barrios | barri → barri × day × segment, `viajes` | **Yes**: the code map (barri names), and residents (segment Residente) | Yes |
| T1, T4 | `visitantes_unicos_*_yearmon` | month | No longer: used by the monthly index, dropped (no better than chance) | Yes |
| M2, M3 | Movilidad entre municipios / barrios-municipios | – | No | – |
| T3 | `pernoctaciones_semana` | city × week | No | – |
| T6–T9 | regional, national, international and sociodemographic visitors by barri and month | – | No | – |

Real layout: the tourism delivery is one zip (`output_limite_legal_turismo_v2.zip`) with one file per month and table;
the mobility delivery is a folder of daily files, aggregated once by `data_prep/` (section 4).

## 3. Public data (`data/public/`)

| File | Source | What it gives |
|---|---|---|
| `Padro_population_by_neighbourhood_2023_2025.csv` | Open Data BCN (padró) | residents per barri and year: the denominator of every ratio (a day uses the latest register year ≤ its year). Barris under 5,000 residents are never ranked |
| `barris.geojson` | Ajuntament de Barcelona / CartoBCN (CC BY 4.0) | barri polygons: maps, venue → host barri, neighbours, distance rings |
| `calendar_bcn_2023_2025.csv` | official work calendar + sourced event dates | public holidays, critical periods (Christmas, Easter, summer) and every edition of the recurring events, with source and check |
| `event_register.csv` | Fira Barcelona, venues, Ajuntament | one row per event: venue, coordinates, venue type, source (rule in `docs/EVENT_VENUES.md`) |
| `events_bcn_2023_2025.csv` | sourced event list (attendance, venue, links) | the source the calendar and the register cite |
| `open/iris_barri_day.csv.gz` | Open Data BCN, IRIS | cleaning, noise and civic complaints per barri and day, built by `data_prep/open_data.py` (`open/SOURCES.md`) |
| `routes/marathon.json` | course landmarks | approximate marathon route for the map (an official `marathon.gpx` replaces it) |

## 4. Files made once from the Telefónica delivery (`data/telefonica/`, never committed)

| File | Made by | Content |
|---|---|---|
| `mobility_monthly_od_codemap.csv` (+ monthly aggregate) | `python -m data_prep.aggregate_mobility` | the map from Telefónica's raw barri codes to official barris, built from M1's names |
| `mobility_daily_od.csv.gz` | `python -m data_prep.aggregate_mobility_daily` | trips per day × origin barri × destination barri, one column per segment (Internacional, Nacional, Regional, Residente) |

## 5. Cleaning decisions (what the code does and why)

| # | Decision | Reason | Code |
|---|---|---|---|
| 1 | Barri codes are normalised to 9 digits (`80190101` → `080190101`) | The files mix 8 and 9 digits | `shared/codes.py` (`normalise_code`) |
| 2 | The 4 digits after `08019` are undocumented. Two readings fit the PDF; the code tests both against the barri **names** in M1 and keeps the one that reproduces them, and stops if neither covers 95% of the 73 barris | A wrong mapping would silently mix barris | `shared/codes.py` (`build_code_map`), `data_prep/aggregate_mobility.py` |
| 3 | T5 has codes but no names; it reuses the code map built from M1 | Only way to join it | `shared/tourism.py` (`load_barrio_day`) |
| 4 | Joins use codes, never names | Names differ between files ("el Poble-sec" vs "el Poble Sec") | everywhere |
| 5 | NA stays NaN; only the disjoint segments of one barri and one day are added; `completeness` = non-NA segments / 5 | NA is a lower bound, not zero | `shared/tourism.py` (`day_totals`) |
| 6 | The measure is visitors per resident, and each barri is compared with its **own** ordinary days (weekday-matched, same season) | Removes size and normal level: "busier than its own average day" | `shared/periods.py` (`daily_panel`, `window_stats`) |
| 7 | The forecast leaves out Regional day visitors (`no_regional`); events count everyone (`all`) | Regional visitors are mostly commuters: they fall on holidays and hide the tourist peak; a festival crowd from Catalonia still fills the streets | `config/forecast_config.json`, `config/event_config.json` |
| 8 | Residents = trips into a barri from other barris (segment Residente), per resident | Tourism tables only count people from outside Barcelona | `people/model.py` (`trip_panels`) |
| 9 | 8 barris whose level relative to the city jumps more than 2x between the same month of two years are kept in the files but left out of rankings | Breaks in the mobile data, all on the northern edge, none touristic | `forecast/run_v1.py` (quality flags) |

## 6. Known limits of the data

- **Censoring in mobility:** flows under 15 per day and segment are 0, so small flows are lost.
- **Suppression in tourism:** small barris lose segments to NA, so their visitor counts are lower bounds.
- **Population denominators change:** per-resident ratios in barris with fast population change (la Marina del Prat
  Vermell +71% residents 2023→2025, la Clota +53%) partly reflect residents, not visitors.
- **Daily grain:** a night that runs past midnight (the Sant Joan revetlla) is split over two days.
- **Fira Gran Via is in L'Hospitalet**, outside the data; its events are read through the gateway barri, la Marina de Port.
- **Two and a half years:** one or two earlier editions of each peak; the sealed forecasts (Sep 2025 – Aug 2026) can
  only be scored on data Telefónica has and we do not (`python -m forecast.score_sealed`).

## 7. Inconsistencies found in the PDF

1. The mobility section announces "4 files" and the tourism section "8 files" but lists 3 and 9; the table guide uses M1–M3 and T1–T9.
2. T1/T4 define Turista as one night "in the municipality"; T2/T5 as one night "in the month to which the day belongs".
3. The barri-code format is shown with 8 digits in the examples (`80190101`) while the municipality code has 5 (`08019`).
4. The sociodemographic table header says "internacionales" although the table covers all origins.
5. T4 and T5 give no barri name, so code matching depends on M1.
