# RADAR·BCN · the pitch

**One line:** crowd weather for each of Barcelona's 73 barris, every week. It gives the chance that each barri will
be crowded, and lets the city steer visitors, schedule itself around the crowds, share the tourist tax fairly and
test what works, instead of only spending more. Built on Telefónica Smart Steps data.

The dashboard *is* the pitch. Press **Present ▶** (top right): it walks through the story below step by step,
jumping to the right tab and view, with captions built from the real numbers. Use ← → or space; Esc to leave.
Open `outputs/real/dashboard/RADAR-BCN.html` (offline, one file) and present from it. All figures are ratios,
probabilities, day counts and ranks from the real runs. Rerun the pipeline and check them before presenting.

## The new perspective: four levers that cost almost nothing

The usual answer to tourist crowds is a bigger budget: more cleaning, more police, more buses. Those are useful,
but they are what every city already does. A forecast that says *where* and *when*, weeks ahead, opens four cheaper
levers:

| Lever | What changes | Who acts | In the product |
|---|---|---|---|
| **Steer the crowd** | Not more resources for the crowd, but fewer people in the same street: the same visitors, spread better | Tourist offices and the Visit Barcelona app, hotels, tour operators, cruise excursions, attractions with time slots (Sagrada Família, Park Güell) | Every forecast hotspot lists calm barris within 3.5 km (Forecast → click a hotspot) |
| **Schedule the city around its crowds** | The city stops adding its own disruption (roadworks, street closures, filming, markets, public meetings, big-event permits) on top of a peak | District offices, permits, mobility, culture | Best weeks and weeks to avoid for each barri, for the next four months (My barri) |
| **Share the tourist tax by who carries the load** | A fund for neighbourhoods shared by residents × crowded days, not per resident: a fair key anyone can check | Ajuntament, neighbourhood associations, the city council | Crowded days per barri and the share of the fund under three rules (Fair share) |
| **Prove what works** | The placebo test that proves an event's footprint measures any policy: did the tourist-flat phase-out, the tax rise or cruise limits reduce the crowds, or move them next door? | Ajuntament, Generalitat, researchers | Event footprints today (Events → "Caused by the event"); policy monitor next |

## 3-minute script (with the click path)

| Time | Say | Show |
|---|---|---|
| 0:00 | "Barcelona answers crowds with budget: more cleaning and police in the same central barris, every peak. But every peak lands somewhere different." | **Why RADAR** · The problem |
| 0:25 | "Events reshape the map. We compare every edition with comparable days *without* the event, so this is what the event itself adds, in its barri and around it." | **Events** → the top proven event |
| 0:50 | "Year-on-year growth does not repeat. **Where and when the crowds land does**, barri by barri. So we forecast them like the weather." | **Why RADAR** · The insight |
| 1:05 | "Every week, every barri gets a chance of crowds: '76% chance la Barceloneta is crowded next week'. Click a hotspot and RADAR shows the calm barris nearby, so the city can **steer** visitors there instead of adding police." | **Forecast** → Every week → click a hotspot |
| 1:30 | "The city also creates crowds and disruption. Each barri gets its calm weeks for roadworks, closures and markets, so the city **schedules itself** around the peaks." | **My barri** |
| 1:50 | "Some barris live with crowds a few days a year, others for months. A tourist-tax fund shared per resident ignores that. RADAR gives a fair key: **residents × crowded days**." | **Fair share** |
| 2:10 | "Does it work? Picking 10 barris two weeks ahead, RADAR covers **66% of the extra visitors**; the usual busiest barris cover 49%. It finds **72% of the hotspots**; the usual map finds 25%. And its weekly chances are honest: when it says 70%, it happens about 70% of the time." | **Proof** → coverage and calibration cards |
| 2:35 | "Every test had its rules committed before it ran, and the forecasts after August 2025 are sealed with a public fingerprint: Telefónica can score us on data we have never seen. Four levers, three customers, almost no extra budget." | **Why RADAR** · Beyond spending more, Who pays |

Check the probability claims against `outputs/real/forecast_v3/V3_SHEET.md` before saying them: v3 has not been
run on real data yet.

## Who buys it and why

| Customer | Pain | What they get | How it is paid for |
|---|---|---|---|
| Ajuntament (districts, permits, mobility, tourism, neighbourhood funds) | Decisions are made by habit and static maps, and the answer is always more budget | Weekly crowd weather, steering lists, calm-week planner, fair-share key, proven event footprints, policy tests | Yearly city licence; pilot on one district for one season |
| Telefónica | Smart Steps sells raw indicators that clients must interpret | Crowd weather as a finished product for every city it covers, privacy by design (only aggregated ratios) | A product line on top of Smart Steps; Barcelona as the proven case |
| Event organisers, venues, insurers, tour operators, business associations | Do not know where their crowd spills over, or when the barri is already full | Event footprints, weekly chances of crowds, calm alternatives | Per-event report or subscription |

## Hard questions

- **"How accurate is it?"** Model v2 ranks the barris that will rise most with a rank correlation of 0.50 over 26
  peaks, 14 days ahead. Half of its top-10 risers are real top-10 risers (by chance: 15%). Model v3 adds a weekly
  forecast with probabilities, tested on every week of 2024–25 (see V3_SHEET). Accuracy fades after about four
  months, and forecasts further ahead are labelled *provisional*.
- **"Why not just use last year?"** Last year's pattern is a strong baseline, and the first model only matched
  it. Model v2 beats it: +0.07 rank correlation, 90% interval [+0.01, +0.14], with the success rule fixed before
  the run. It also finds more hotspots (72% vs 64%). On the share of extra visitors covered they are close (66% vs
  64%, not significant): most of the gain over the usual map comes from each barri's own calendar repeating, which
  is exactly the insight.
- **"You tuned it until it worked."** Every model and test had its rules committed before its single real run,
  and each sheet flags any change since. v3 is judged on the ordinary weeks, which no earlier model was ever scored
  on. The forecasts after August 2025 are sealed.
- **"Steering just moves the problem."** Steering only suggests barris forecast to be calm, nearby, with an
  existing visitor base, and the next forecast measures whether the crowd moved. That is the "prove what works" lever.
- **"Privacy?"** No counts leave the platform: only ratios versus each barri's own average day, probabilities, day
  counts and ranks.
- **"What about residents?"** Residents get their barri's crowd weather and a fairer share of the tourist tax.
  We also tested citizen complaints (IRIS): they did not track the peaks, so waiting for complaints means reacting late.
- **"Data problems?"** Eight barris on the northern edge have breaks in the mobile data. They are flagged and left
  out instead of producing false alarms.

## Roadmap

1. **Policy monitor**: the placebo test applied to tourism policies (tourist-flat phase-out, tax rises, cruise
   limits), with dates fixed before looking.
2. **Live weekly refresh** with the latest Smart Steps data, and the briefing in every district's inbox.
3. **Steering in the channels visitors use**: the Visit Barcelona app, hotel desks, tour and cruise operators.
4. **More cities**: the same pipeline and the same per-barri logic, wherever Telefónica has data.
