# Daily event impact model

This is an exploratory daily model for estimating visitor pressure in each of Barcelona's 73 barris on listed event dates. The prediction unit is **one event date × one barri**. If several events overlap on a date, their exposures are combined and their IDs appear together in the output; the model does not claim to separate overlapping events.

## Inputs and variants

- T5 daily unique visitors by barri, origin and visitor type from the Telefónica archive.
- The existing code map to official barri codes.
- The event-day CSV, including the mapped venue neighbourhood, category and schedule evidence.
- Monthly non-resident origin-to-destination mobility, used only to measure links between an event barri and other barris.

Before reading T5 or mobility data, the runner validates every neighbourhood token in the event CSV against the `name` column of `mobility_monthly_od_codemap.csv`. One blank, generic or unmatched token stops the run and produces an error listing every affected event, name, municipality, scope, date and CSV row number. Row numbers count the header as row 1; consecutive row numbers are compacted into ranges. Names are normalized for accents, case and articles; parenthetical notes are ignored only for matching. There is no silent drop or bypass in the standard runner.

The command runs three definitions: `international` (primary), `no_regional`, and `all_visitors` (sensitivity analyses). The variants are reported side by side; the model does not select whichever produces larger effects. T5 counts are formed by summing disjoint origin/type cells within one day and barri. Suppressed cells are not changed to zero. A sum with suppressed cells is a lower bound, so each row also carries segment completeness.

Expected or realized edition attendance is not used as a predictor. The current CSV mostly has edition totals, which are not daily attendance and may only have been published after the event. Predictions use event date, category, and neighbourhood exposure. Source publication dates and schedule evidence are carried into the result so schedule uncertainty is visible.

## Model

For barri *j* and date *d*, first estimate an ordinary-day seasonal baseline `B(j,d)`. It is the latest available year’s median for the same barri, month and weekday, with fallbacks to the barri-month, barri-wide and city-median month-weekday cells. All listed event dates are excluded from the ordinary-day pool. Only records dated before the prediction’s `model_as_of` are used.

Then model the event-day residual on the log scale:

```text
r(j,d) = log(1 + observed_visitors(j,d)) - log(1 + B(j,d))
r(j,d) = intercept + β·citywide_exposure + γ·direct_exposure
          + δ·spillover_exposure + error
```

The coefficients are fitted with ridge regularization (`ridge=5` by default). `citywide_exposure` counts active events by category on that date. `direct_exposure` counts events whose named venue barri matches the target barri. `spillover_exposure` sums pre-event, symmetric, normalized mobility links from mapped event barris to the target barri. The predicted visitor count is `max(0, exp(log(1+B) + fitted residual) - 1)`; the predicted uplift is that count minus the baseline.

For a date already covered by the visitor data, the model performs a day-ahead rolling backtest: it fits on dates strictly before that event date. For a date after the available visitor data, it uses all visitor and mobility data available through the `as_of` cutoff. Historical actual counts are included only as outcomes for later comparison, not as predictors. Multi-day events can use earlier days of the same event to update later day-ahead forecasts.

## Output files

The default output directory is the gitignored `outputs/real/events/`:

- `event_predictions_<variant>.csv`: one row per event date × all 73 barris; baseline, predicted count, change and percent change, actual outcome when available, direct/spillover exposure, location/schedule metadata and model cutoff.
- `event_coefficients_<variant>.csv`: each date-specific model’s intercept and category exposure coefficients.
- `event_coverage_<variant>.csv`: training dates/rows and neighbourhood baseline coverage for each prediction date.

`prediction_low_80` / `prediction_high_80` are omitted until at least 10 earlier event dates exist. After that, they are nominal bands based on the in-sample robust residual spread; they are **not calibrated 80% guarantees**. Log-scale exposure contributions are included separately and are additive in the fitted equation, but they are not causal attributions.

Run all variants:

```powershell
python event_impact.py --variant all
```

Run one variant or set a historical information cutoff:

```powershell
python event_impact.py --variant international --as-of 2025-06-01
```

Create visual summaries from the generated prediction files:

```powershell
python visualize_event_impact.py
```

PNG files are written to `outputs/real/events/figures/`: one neighbourhood-by-event heatmap, one predicted-change comparison by direct/spillover/unmapped exposure, and one observed-versus-day-ahead-predicted backtest chart per variant, plus a cross-variant comparison. The heatmap summarizes each event-date combination across its days with medians. No visitor counts are summed across barris. The backtest plot uses rows with at least 60% segment completeness by default and labels observed counts as potential lower bounds.

## Interpretation limits

This estimates associations with event exposure, not causal effects. With only 2023–2025 daily data and a limited number of editions, event categories and locations repeat sparsely. Holidays, weather, transport disruptions and other unlisted events can coincide with an event and remain confounders. An event location must exist in the 73-barri code map to run. Fira Gran Via is in L'Hospitalet, outside Barcelona; its rows name la Marina de Port as the gateway barri under the venue rule in [EVENT_VENUES.md](EVENT_VENUES.md), so its "direct" exposure is a proxy, not the venue itself. Generic labels such as "multiple neighbourhoods" also fail until replaced by explicit mapped names.

The rolling outputs are honest day-ahead backtests with respect to visitor outcomes, but whether the schedule was publicly known by each historical cutoff cannot be proven where the event CSV's publication date is blank. Read `schedule_source_published_on`, `schedule_evidence`, `event_neighbourhoods` and `unmapped_event_ids` before treating a result as an ex-ante forecast.
