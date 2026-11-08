import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nbf.v4.new_markdown_cell(s.strip("\n"))
code = lambda s: nbf.v4.new_code_cell(s.strip("\n"))

nb.cells = [
md("""
# 06 · Recalculation with all data and risk outlook Sep 2025 – Aug 2026 (WBS 1.5.1, 1.5.2) · v0.1 draft

**What this is.** The same index as notebook 05 (same recipe, same fixed weights), recalculated on the last 12 months
(Sep 2024 – Aug 2025, each month against the same month a year earlier), then read forward one year as a **risk level,
an expected direction, the main drivers and an uncertainty** for each barri.

**What this is not.** It is not a forecast of visitors, and it cannot be validated: there is no data after Aug 2025
(Work Plan, "Out of scope"). What was validated is the *recipe*, on Jan–Aug 2025 (notebook 05).

| Part | How it is built |
|---|---|
| Risk level | level of `projected = ETI + trend_weight × delta` among rated barris that are not already saturated (cuts: 10 / 25 / 50 %) |
| Direction | `delta` = ETI of Mar–Aug 2025 minus ETI of Sep 2024–Feb 2025. **Relative** to the other barris: "Rising" = gaining on the rest |
| Drivers | contribution of each component to the score, plus recent acceleration; the largest ones are named |
| Uncertainty | the level is recomputed leaving out each month, each component, and with trend weight 0 / 1 / 2 (195 scenarios). **Confidence = share of scenarios that agree.** Not a probability |

> **Confidentiality.** `MODE = "synthetic"` needs no Telefónica file. `MODE = "real"` reads only `data/telefonica/` (gitignored); outputs go to `outputs/real/` (gitignored).
> **Synthetic results prove the code, not the idea.**
"""),
code("""
# ---- CONFIG ------------------------------------------------------------------------------------
MODE = "synthetic"      # "synthetic" = fake data, no confidential files | "real" = Telefonica files

POP_PATH     = "data/public/Padro_population_by_neighbourhood_2023_2025.csv"      # public (Open Data BCN)
REAL_MONTHLY = "data/telefonica/mobility_monthly_od.csv"                          # from aggregate_mobility.py
REAL_CODEMAP = "data/telefonica/mobility_monthly_od_codemap.csv"                  # from aggregate_mobility.py
REAL_TOURISM = "data/telefonica/output_limite_legal_turismo_v2.zip"               # the tourism zip (T1, T4, ...)
SEGMENTS     = ("Internacional", "Nacional", "Regional")                          # visitors only (mobility)

ALL_MONTHS   = ("2023-01-01", "2025-08-01")   # defines 'already saturated' (the whole period)
FINAL_WINDOW = ("2024-09-01", "2025-08-01")   # indicator window: last 12 months vs the same months a year earlier
TREND_WEIGHT = 1.0                            # half-years of the same relative change carried forward (0 none, 2 = full linear)
GEOMETRY_PATH = "data/public/barris.geojson"  # Open Data BCN barri boundaries (public, not shipped); a grid is drawn if absent
OUT_DIR = f"outputs/{MODE}"
"""),
code("""
import os, tempfile, textwrap, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import codes as C, eti as E, fixture as F, indicators as I, outlook as O, pipeline as P, riskmap as RM, spillover as sp
import telefonica_io as T, tourism as TM
from make_synthetic import make_synthetic_flows, make_synthetic_tourism, PLANTED_EMERGING, PLANTED_SATURATED

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.max_colwidth", 110); pd.set_option("display.width", 220)
pop = sp.load_population(POP_PATH)
names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
official = pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
print(f"MODE={MODE}")

if MODE == "synthetic":
    d = make_synthetic_tourism(pop)
    cmap = C.build_code_map(pd.DataFrame({"code": [F.raw_code(int(c), digits=8) for c in official.neighbourhood_code],
                                          "name": official.neighbourhood_name}), official)
    tmp = tempfile.mkdtemp(); zpath = os.path.join(tmp, "turismo.zip")
    F.write_tourism_zip(d["T4"], d["T1"], zpath)                      # go through the real loader, not around it
    flows_m = sp.monthly_flows(sp.standardise_flows(make_synthetic_flows(pop)))
elif MODE == "real":
    cmap, zpath = C.load_codemap(REAL_CODEMAP), REAL_TOURISM
    flows_m = T.load_monthly_aggregate(REAL_MONTHLY, segments=SEGMENTS)
else:
    raise ValueError("MODE must be 'synthetic' or 'real'")

tv = TM.load_barrio_month(zpath, cmap)
tc = TM.load_city_month(zpath)
months = pd.DatetimeIndex(sorted(tv["month"].unique()))
assert tv["barrio"].nunique() >= 70 and len(months) >= 24, "T4 coverage too low: check the code map (risk R3) and the file."
print(f"T4: {months.min():%Y-%m} to {months.max():%Y-%m} ({len(months)} months), {tv['barrio'].nunique()} barris; mobility months: {flows_m['month'].nunique()}")
"""),
code("""
# ---- 1.5.1 recalculation with all data ----
rec = P.recalculate(pop, tv, tc, flows_m, ref=ALL_MONTHS, window=FINAL_WINDOW)
idx = rec["index"]
print("Saturated set S (top-10 visitor pressure over the whole period):", ", ".join(f"{c} {names[c]}" for c in rec["saturated"]))
print(f"Window {rec['window'][0]:%b %Y} - {rec['window'][-1]:%b %Y}. Index for {idx['eti'].notna().sum()} of 73 barris = {E.coverage(idx):.0%} "
      f"(Charter objective 4: >= 95%); eligible for ranking: {int(idx['eti_eligible'].sum())}")
"""),
code("""
# ---- 1.5.2 outlook ----
out = O.build_outlook(rec, trend_weight=TREND_WEIGHT)
tb, ob = out["table"], out["objectives"]
view = tb.join(names.rename("name"))
risk = view[view.at_risk].sort_values("outlook_rank")
show = ["name", "risk_level_now", "outlook_level", "direction", "confidence", "rank_p10", "outlook_rank", "rank_p90", "drivers"]
print(f"At risk = outlook level Very high or High among rated, non-saturated barris: {ob['n_at_risk']} barris "
      f"({ob['n_at_risk_low_confidence']} with Low confidence). Rank 1 = highest.")
display(risk[show].round(1).reset_index())
print("Level counts:", view["outlook_level"].value_counts().to_dict())
print("Direction counts (rated barris):", view.loc[view.outlook_level != RM.NOT_RATED, "direction"].value_counts().to_dict())
"""),
code("""
# ---- how much to trust it: three honest diagnostics ----
print(f"1) Dead band for 'Stable': |delta| <= {out['dead_band']:.2f} z-units (0.5 x robust spread of delta).")
print("2) Does the ranking persist from the first to the second half of the window? (Spearman; the outlook assumes trends continue)")
display(out["persistence"].round(2).to_frame().T)
print("3) Who enters or leaves the at-risk list if the trend is ignored (0) or fully extrapolated (2)?")
ts = out["trend_sensitivity"].reset_index(drop=True)
for c in ("left_vs_default", "joined_vs_default"):
    ts[c] = ts[c].apply(lambda l: ", ".join(names[x] for x in l) or "-")
display(ts)
print("Agreement with the reported level, by what is perturbed (at-risk barris):")
display(view[view.at_risk].sort_values("outlook_rank")[["name", "level_agreement", "agree_months", "agree_components", "agree_trend", "confidence"]].round(2).reset_index())
"""),
code("""
# ---- chart: where does each at-risk barri sit, and how far can that move? (emphasis style) ----
SURFACE, BLUE, GRAY = "#fcfcfb", "#2a78d6", "#898781"
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams["font.family"] = ["DejaVu Sans"]
short = lambda s: textwrap.shorten(s, 30, placeholder="...")
r = risk.iloc[::-1]
fig, ax = plt.subplots(figsize=(9, max(3.2, 0.36 * len(r) + 1.4)))
fig.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.spines["bottom"].set_color(BASE); ax.tick_params(axis="x", colors=GRAY, length=0, labelsize=9); ax.tick_params(axis="y", colors=INK2, length=0, labelsize=9)
ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
robust = r["confidence"].isin(["High", "Medium"]).to_numpy()
lo, hi = np.minimum(r["rank_p10"], r["outlook_rank"]), np.maximum(r["rank_p90"], r["outlook_rank"])
for yi, (a, b, c, ok) in enumerate(zip(lo, hi, r["outlook_rank"], robust)):
    ax.hlines(yi, a, b, color=BLUE if ok else GRAY, linewidth=2, alpha=0.45)
    ax.plot([c], [yi], "o", markersize=8, color=BLUE if ok else GRAY, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.text(max(b, c) + 0.8, yi, f"{r['outlook_level'].iloc[yi]} · {r['direction'].iloc[yi]}", va="center", color=INK2, fontsize=8)
ax.set_yticks(range(len(r))); ax.set_yticklabels([short(n) for n in r["name"]])
ax.set_xlim(0, max(hi.max() + 14, 20)); ax.set_xlabel("rank among rated, non-saturated barris (1 = highest outlook score); bar = 10th to 90th percentile across scenarios", color=INK2, fontsize=8.5)
ax.plot([], [], "o", color=BLUE, label="Confidence High or Medium"); ax.plot([], [], "o", color=GRAY, label="Confidence Low")
ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
ax.set_title(f"At-risk barris, Sep 2025 - Aug 2026: position and how far it moves\\n({MODE} data, unvalidated outlook)", loc="left", color=INK, fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/outlook_ranges.png", dpi=160, facecolor=SURFACE); plt.show()
"""),
code("""
# ---- map of the outlook level (WBS 1.5.4 style; the schematic grid is NOT a map) ----
lv = pd.Series(pd.Categorical(tb["outlook_level"], categories=RM.ORDER, ordered=True), index=tb.index, name="outlook_level")
if os.path.exists(GEOMETRY_PATH):
    geo, schematic = RM.load_geometry(GEOMETRY_PATH), False
else:
    geo, schematic = RM.fake_geometry(names), True
    print(f"No geometry file at {GEOMETRY_PATH}: drawing a schematic grid. Download the barri boundaries from Open Data BCN to get the real map.")
fig = RM.draw(geo, lv, f"Risk outlook Sep 2025 - Aug 2026 ({MODE} data, unvalidated)", label=list(risk.index[:5]), schematic=schematic)
fig.savefig(f"{OUT_DIR}/outlook_map.png", dpi=160, facecolor=RM.SURFACE); plt.show()
print(lv.value_counts().reindex(RM.ORDER).to_string())
"""),
code("""
# ---- Charter objectives this notebook can speak to ----
print(f"4  index for >= 95% of barris: {ob['objective_4_coverage']:.0%}")
print(f"1  at-risk barris outside Ciutat Vella: {len(ob['objective_1_at_risk_outside_ciutat_vella'])} (needs >= 5) -> "
      f"{'MET' if ob['objective_1_met'] else 'NOT met'}")
print(f"   ...of which not flipping to another level under the scenarios (confidence High/Medium): "
      f"{len(ob['objective_1_robust_outside_ciutat_vella'])} -> {'MET' if ob['objective_1_robust_met'] else 'NOT met'}")
print("   Read the first count with care: 'at risk' is the top 25% of the rated barris BY RANK, so about a quarter of them are flagged whatever the data say.")
print("   The second count is the stronger statement; the 2025 validation (notebook 05) is what says the ranking means something.")
if MODE == "synthetic":
    print(f"[synthetic only] planted emerging barris among the at-risk: {len(set(risk.index) & set(PLANTED_EMERGING))}/{len(PLANTED_EMERGING)}")
"""),
code("""
# ---- export ----
view.reset_index().to_csv(f"{OUT_DIR}/outlook_v0.1.csv", index=False)
out["trend_sensitivity"].to_csv(f"{OUT_DIR}/outlook_trend_sensitivity_v0.1.csv", index=False)
out["persistence"].to_csv(f"{OUT_DIR}/outlook_persistence_v0.1.csv")
json.dump({**{k: v for k, v in ob.items()}, "settings": {k: str(v) for k, v in out["settings"].items()}},
          open(f"{OUT_DIR}/outlook_objectives_v0.1.json", "w"), indent=2, default=str)
print("written:", sorted(f for f in os.listdir(OUT_DIR) if f.startswith("outlook")))
"""),
md("""
## Read this before quoting any of it

1. **The outlook is unvalidated by design.** Only the recipe was tested (Jan–Aug 2025). Say "scenario", not "forecast".
2. **Everything is relative.** Levels and directions compare each barri with the others: a barri can be "Easing" while its visitors still grow,
   if it grows slower than the rest. The index says nothing about absolute visitor numbers.
3. **`trend_weight`, the dead band and the 80 % / 50 % confidence cuts are conventions**, fixed before looking at real results. Scenario 3
   above shows how much the at-risk list depends on the trend weight; if it changes a lot, report the list that survives all three.
4. **Confidence is sensitivity to our own choices and to single months,** not the probability that a barri saturates, and it does not cover
   data errors, the saturated set S (held fixed) or events after Aug 2025 (new rules, mega-events).
5. **The delta rests on two half-years.** With six months each, one unusual month moves it. The `agree_months` column shows which barris are fragile that way.
6. **A recommended action level (Charter objective 3, WBS 1.5.7) is not computed here.** It should use level, direction *and* confidence together:
   a "Very high · Low confidence" barri and a "High · High confidence" barri should not get the same message.
"""),
]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, "06_outlook_and_drivers.ipynb")
print("notebook written")
