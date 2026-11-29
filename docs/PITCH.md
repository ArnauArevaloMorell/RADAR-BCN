# RADAR·BCN · the pitch

**One line:** a crowd forecast for each of Barcelona's 73 barris. Before every peak (Christmas, Easter, summer,
Primavera Sound, MWC…) it says which barris will be busier than their average day, by how much, and what to do.
It is built on Telefónica Smart Steps data.

The dashboard *is* the pitch. Press **Present ▶** (top right): it walks through the story below in 8 steps, jumping to the right tab and view, with captions built from the real numbers. Use ← → or space; Esc to leave. Open `outputs/real/dashboard/RADAR-BCN.html` (offline, one file) and present from it.
All the figures below are ratios and ranks from the real run on 28/11/2026. Rerun the pipeline and check them
before presenting.

## 3-minute script (with the click path)

| Time | Say | Show |
|---|---|---|
| 0:00 | "Barcelona plans tourist pressure from habit: more cleaning and police in the centre, every peak. But every peak lands somewhere different." | **Why RADAR** · The problem |
| 0:30 | "Events reshape the map, and we can prove it: each edition is compared with comparable days without the event. Twelve events are proven, six of them by the test we fixed before seeing any result. MWC adds +145% visitors to la Marina de Port, Primavera Sound +139% to el Besòs, Festa de Gràcia +75%. Christmas fills residential barris like la Salut. No static map shows that." | **Events** → MWC, then Primavera Sound |
| 1:00 | "Year-on-year growth does not repeat. **Where and when the peaks land does.** So we forecast peaks, like a weather forecast." | **Why RADAR** · The insight |
| 1:20 | "This is the next peak. Each barri gets crowd weather (calm, watch, prepare, act), how much busier than its own average day, and the measures. Every Monday the district gets this briefing." | **Forecast** → click a barri → *Print briefing* |
| 1:50 | "If you are a district, a trader or a resident, this is your barri's calendar." | **My barri** → pick one |
| 2:10 | "Does it work? If the city can reinforce 10 barris before each peak and picks them with RADAR two weeks ahead, it gets **84% of the best possible choice**: as good as 84% of what you would pick knowing the answer. Reinforcing the usual busiest barris gets 62%. On hotspots RADAR gets **77% of the best possible**; the usual map 27%. That is 21 of 26 peaks of 2024–25, each forecast with only the data available at the time, with rules we fixed and published before running it." | **Proof** → the coverage card, then pick Summer 2025 |
| 2:40 | "We also sealed forecasts for September 2025 to August 2026 with a public fingerprint, before the dates. Telefónica can score us on data we have never seen. One forecast, three customers: the Ajuntament, Telefónica, and the neighbourhoods and their businesses." | **Why RADAR** · Proof you can check, Who pays |

## Who buys it and why

| Customer | Pain | What they get | How it is paid for |
|---|---|---|---|
| Ajuntament (districts, cleaning, Guàrdia Urbana, mobility) | Resources go where they went last year | Monday briefing per district, act/prepare map 2 weeks to 4 months ahead, event footprints for permits | Yearly city licence; pilot on one district for one season |
| Telefónica | Smart Steps sells raw indicators that clients must interpret | A finished product on top of Smart Steps that works for any city it covers, with privacy by design (only aggregated ratios) | Adds value to Smart Steps contracts; a template for other cities |
| Event organisers, TMB, business associations, hotels | Do not know where visitors spill over | Event footprint and barri calendar | Per-event report, or a subscription for associations |

## Hard questions

- **"How accurate is it?"** The model in the product (v3) ranks the barris that will rise most with a rank correlation
  of 0.51 over 26 peaks, 14 days ahead; half of its top-10 risers are real top-10 risers (by chance: 15%). It also
  gives a chance of crowds for every week, and those chances are honest: on 81 weeks never used to choose a model they
  beat seasonal climatology (Brier skill +0.37, interval [+0.29, +0.45]). Accuracy fades after about four months;
  further ahead the forecast is labelled *provisional*.
- **"Why not just use last year?"** Last year's pattern is a strong baseline, and the first model only matched
  it. Model v2 beats it: +0.07 rank correlation, 90% interval [+0.01, +0.14], with the success rule fixed before
  the run, and v3 beats it again on every week of 2024–25 (+0.045, [+0.003, +0.087]). Most of the gain over the usual
  map comes from each barri's own calendar repeating, which is exactly the insight; RADAR turns it into levels,
  measures and a briefing.
- **"You tuned it until it worked."** The rules for model v2 and the coverage measure were committed before the
  single real run, and the sheet flags any change since. The forecasts for September 2025 to August 2026 are sealed
  with a public fingerprint: Telefónica can score them on data we have never seen. For events we say exactly what
  happened: 6 were proven by the test fixed before the run; it was too strict for one-day and city-wide events, so we
  added looser tests afterwards and 6 more pass. Those tests accept a venue at p ≤ 0.10 and up to about 1 in 5 of the
  barris they list may be chance; the dashboard labels which test proved each event.
- **"Privacy?"** No counts leave the platform: only ratios versus each barri's own average day, ranks and levels.
- **"What about residents?"** Telefónica's mobility data shows them too: at a peak, residents rise in the same barris as
  tourists (correlation +0.46 across barris), so the peaks are shared and the plan must serve both. Complaints (IRIS) do
  not track the peaks, so waiting for complaints means reacting late.
- **"Sant Joan?"** Proven for overnight tourists on the beaches (la Barceloneta, el Poblenou, la Vila Olímpica) on
  the night of 23 June, the revetlla. Residents' trips fall across the rest of the city that night (a long weekend,
  and a party that runs past midnight, which daily data splits over two days), so we show who fills the beach, not a
  bigger number than the data supports.
- **"Data problems?"** Eight barris on the northern edge have breaks in the mobile data. They are flagged and left
  out instead of producing false alarms.

## Roadmap

1. **Weekly refresh** with the latest Smart Steps data, and the briefing in every district's inbox.
2. **Further ahead**: cruise calendars and weather, to stretch reliable forecasts past four months.
3. **More cities**: the same pipeline and the same per-barri logic, wherever Telefónica has data.
