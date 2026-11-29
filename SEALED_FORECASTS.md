# Sealed forecasts

Each block below is the SHA-256 fingerprint of a forecast file made by `python run_forecast.py --seal` from the
Telefónica data available at that time. The forecasts themselves are derived from confidential data and are not in
this repository; the fingerprint proves they have not changed since the date shown.

To check a seal: check out the code commit it names, put the same Telefónica files in `data/telefonica/`, run
`python run_forecast.py`, and compare the sha256 it prints with the one below. To score the forecasts, compare each
barri's `forecast_pct` with its actual uplift in the window, computed the same way (`forecast.py`).

The blocks below name the files as they were at the commit each one cites. Since tag v2.0 the code lives in folders:
`run_forecast.py` is `python -m forecast.run_v1`, `run_forecast_v2.py` is `python -m forecast.run_v2`, `run_forecast_v3.py` is
`python -m forecast.run_v3`, `score_sealed.py` is `python -m forecast.score_sealed`, `forecast.py` is `forecast/v1.py`, and the
rules files are in `config/`. Contents and results are unchanged.

## Sealed 2026-11-28 15:56 UTC

- sha256 of `outputs/real/forecast/live/live_forecasts.csv`: `30dc334c6cae71417b7c2e502c8ea9e6915635cf89a9146b91f75a737e944cda`
- code commit `53f7807e621eff53585304d3ad0dfafed4a72d75` · forecast_config sha256 `e11edd9eb47a` · calendar sha256 `48d58d82a2fc` · data up to 2025-08-31
- 14 windows: smart_city_2025 (2025-11-04 to 2025-11-06, 64 days ahead), christmas_2026 (2025-12-22 to 2026-01-06, 112 days ahead), mwc_2026 (2026-03-02 to 2026-03-05, 182 days ahead), easter_2026 (2026-03-29 to 2026-04-06, 209 days ahead), godo_2026 (2026-04-13 to 2026-04-19, 224 days ahead), seafood_2026 (2026-04-21 to 2026-04-23, 232 days ahead), sant_jordi_2026 (2026-04-23 to 2026-04-23, 234 days ahead), primavera_2026 (2026-06-03 to 2026-06-07, 275 days ahead), sonar_2026 (2026-06-18 to 2026-06-20, 290 days ahead), sant_joan_2026 (2026-06-23 to 2026-06-24, 295 days ahead), summer_2026 (2026-07-01 to 2026-08-31, 303 days ahead), cruilla_2026 (2026-07-08 to 2026-07-11, 310 days ahead), festa_gracia_2026 (2026-08-15 to 2026-08-21, 348 days ahead), sants_2026 (2026-08-22 to 2026-08-30, 355 days ahead)

## Sealed 2026-11-28 16:04 UTC

- sha256 of `outputs/real/forecast/live/live_forecasts.csv`: `2a0ace7538fab823c758db1bad01e7f5889f489163ac2e6cefe18158eefdd3c5`
- code commit `5ea6f53adf8222c0127b5bbb2b11f5fde6f4939f` · forecast_config sha256 `e11edd9eb47a` · calendar sha256 `48d58d82a2fc` · data up to 2025-08-31
- 14 windows: smart_city_2025 (2025-11-04 to 2025-11-06, 64 days ahead), christmas_2026 (2025-12-22 to 2026-01-06, 112 days ahead), mwc_2026 (2026-03-02 to 2026-03-05, 182 days ahead), easter_2026 (2026-03-29 to 2026-04-06, 209 days ahead), godo_2026 (2026-04-13 to 2026-04-19, 224 days ahead), seafood_2026 (2026-04-21 to 2026-04-23, 232 days ahead), sant_jordi_2026 (2026-04-23 to 2026-04-23, 234 days ahead), primavera_2026 (2026-06-03 to 2026-06-07, 275 days ahead), sonar_2026 (2026-06-18 to 2026-06-20, 290 days ahead), sant_joan_2026 (2026-06-23 to 2026-06-24, 295 days ahead), summer_2026 (2026-07-01 to 2026-08-31, 303 days ahead), cruilla_2026 (2026-07-08 to 2026-07-11, 310 days ahead), festa_gracia_2026 (2026-08-15 to 2026-08-21, 348 days ahead), sants_2026 (2026-08-22 to 2026-08-30, 355 days ahead)
- data-quality flags (left out of rankings): 42, 46, 47, 49, 51, 55, 56, 58
- note: Seal 2 supersedes seal 1 for rankings only: same forecast values; 8 barris with data breaks (Nou Barris area) are flagged and left out of the ranking. Made before any 2025-26 outcome was seen.

## Sealed 2026-11-28 19:44 UTC · model v2

- sha256 of `outputs/real/forecast_v2/live/live_forecasts_v2.csv`: `554f6b7a2aa0d57256b90f5f53839485dcb310746e307dd56eee3a9f31fcb0a3`
- code commit `182557b87377ed69bcf15505306ff13dbd492023` · forecast_v2_config sha256 `5ae4d040ad9c` · calendar sha256 `48d58d82a2fc` · data up to 2025-08-31
- made with `python run_forecast_v2.py --exclude-unverified`; the model-v1 seal above is unchanged
- 14 windows: smart_city_2025 (2025-11-04 to 2025-11-06, 64 days ahead), christmas_2026 (2025-12-22 to 2026-01-06, 112 days ahead), mwc_2026 (2026-03-02 to 2026-03-05, 182 days ahead), easter_2026 (2026-03-29 to 2026-04-06, 209 days ahead), godo_2026 (2026-04-13 to 2026-04-19, 224 days ahead), seafood_2026 (2026-04-21 to 2026-04-23, 232 days ahead), sant_jordi_2026 (2026-04-23 to 2026-04-23, 234 days ahead), primavera_2026 (2026-06-03 to 2026-06-07, 275 days ahead), sonar_2026 (2026-06-18 to 2026-06-20, 290 days ahead), sant_joan_2026 (2026-06-23 to 2026-06-24, 295 days ahead), summer_2026 (2026-07-01 to 2026-08-31, 303 days ahead), cruilla_2026 (2026-07-08 to 2026-07-11, 310 days ahead), festa_gracia_2026 (2026-08-15 to 2026-08-21, 348 days ahead), sants_2026 (2026-08-22 to 2026-08-30, 355 days ahead)
- data-quality flags (left out of rankings): 42, 46, 47, 49, 51, 55, 56, 58

## Sealed 2026-11-28 21:56 UTC · model v3 (weekly, with probabilities)

- sha256 of `outputs/real/forecast_v3/live/live_forecasts_v3.csv`: `dca0564a9a001767d50730dfa6fb197fce424604d29d0cd26e03c616694ef278`
- code commit `d401b0df607adbd6fa5b3d2d5fc42a235152900a` · forecast_v3_config sha256 `e30e76dba86e` · data up to 2025-08-31
- 16 weeks from 2025-09-01 and 14 critical windows; the v1 and v2 seals above are unchanged
