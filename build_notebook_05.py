import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nbf.v4.new_markdown_cell(s.strip("\n"))
code = lambda s: nbf.v4.new_code_cell(s.strip("\n"))

nb.cells = [
md("""
# 05 · Emerging Touristification Index, 2025 validation, clusters and risk map (WBS 1.4.1–1.4.9, 1.5.4) · v0.1 draft

**Question:** built only on 2023–2024 data, does the index single out the barris whose visitor pressure grows in
Jan–Aug 2025 better than the simple baseline "rank by current pressure"?

| Indicator (WBS) | What it measures |
|---|---|
| Visitor pressure (1.4.1) | unique visitors per resident, window mean (never summed over months, days or barris) |
| Growth (1.4.2) | log year-on-year change of that pressure, same months, minus the city (T1) |
| Visitor mix (1.4.3) | year-on-year change in international share and in tourist share, minus the city |
| Spillover (1.4.4) | share of inbound visitor trips from the already-saturated barris, year-on-year, minus the city (notebook 04) |

**Index (1.4.6):** mean of the four robust z-scores, equal weights, fixed before looking at 2025.
**Baseline (1.4.5):** rank by current visitor pressure. **Truth:** relative growth of visitor pressure, Jan–Aug 2025 vs 2024.

> **Confidentiality.** `MODE = "synthetic"` needs no Telefónica file. `MODE = "real"` reads only `data/telefonica/`
> (gitignored); its outputs go to `outputs/real/` (gitignored). Never commit or share them (risk R10).
> **Synthetic results prove the code, not the idea:** the generator plants the answer.
"""),
code("""
# ---- CONFIG ------------------------------------------------------------------------------------
MODE = "synthetic"      # "synthetic" = fake data, no confidential files | "real" = Telefonica files

POP_PATH     = "data/public/Padro_population_by_neighbourhood_2023_2025.csv"      # public (Open Data BCN)
REAL_MONTHLY = "data/telefonica/mobility_monthly_od.csv"                          # from aggregate_mobility.py
REAL_CODEMAP = "data/telefonica/mobility_monthly_od_codemap.csv"                  # from aggregate_mobility.py
REAL_TOURISM = "data/telefonica/output_limite_legal_turismo_v2.zip"               # the tourism zip (T1, T4, ...)
SEGMENTS     = ("Internacional", "Nacional", "Regional")                          # visitors only (mobility)

REF_MONTHS   = ("2023-01-01", "2024-12-01")   # defines 'already saturated' (no 2025)
TRAIN_MONTHS = ("2024-01-01", "2024-12-01")   # indicator window: 2024 vs the same months of 2023
TEST_MONTHS  = ("2025-01-01", "2025-08-01")   # truth: Jan-Aug 2025 vs the same months of 2024
GEOMETRY_PATH = "data/public/barris.geojson"  # Open Data BCN barri boundaries (public, not shipped); a grid is drawn if absent
K = 10                                        # top-k compared (Charter objective 5)
HIT_RULE = "top_quartile"                     # 'hit' = relative growth in the top quartile (team decision; see sensitivity)
OUT_DIR = f"outputs/{MODE}"
"""),
code("""
import os, tempfile, textwrap, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import codes as C, eti as E, fixture as F, indicators as I, pipeline as P, spillover as sp
import telefonica_io as T, tourism as TM, validation as V
from make_synthetic import make_synthetic_flows, make_synthetic_tourism, PLANTED_EMERGING, PLANTED_SATURATED

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)
pop = sp.load_population(POP_PATH)
names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
official = pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
print(f"MODE={MODE}")
"""),
code("""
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

tv = TM.load_barrio_month(zpath, cmap)          # T4: month, barrio, origen, tipo, visitors (NaN = suppressed, <15)
tc = TM.load_city_month(zpath)                  # T1: city-level unique visitors (not the sum of barris)

# ---- data-quality report (read this first on real data) ----
months = pd.DatetimeIndex(sorted(tv["month"].unique()))
seg = TM.segment_totals(tv)
q = pd.Series({
    "T4 months": f"{months.min():%Y-%m} to {months.max():%Y-%m} ({len(months)} found, 32 expected)",
    "barris in T4": tv["barrio"].nunique(),
    "segments suppressed (NA, <15 visitors)": f"{tv['visitors'].isna().mean():.1%}",
    "barri-months with all 5 segments": f"{(seg['completeness'] == 1).mean():.1%}",
    "barri-months below 60% of segments (not compared)": f"{(seg['completeness'] < I.MIN_COMPLETENESS).mean():.1%}",
    "mobility months / barris": f"{flows_m['month'].nunique()} / {flows_m['dest'].nunique()}",
})
print(q.to_string())
assert tv["barrio"].nunique() >= 70 and len(months) >= 24, "T4 coverage too low: check the code map (risk R3) and the file."
"""),
code("""
out = P.run(pop, tv, tc, flows_m, ref=REF_MONTHS, train=TRAIN_MONTHS, test=TEST_MONTHS, k=K, rule=HIT_RULE)
res, obj, idx = out["result"], out["result"]["objectives"], out["index"]
print("Saturated set S (top-10 visitor pressure, 2023-2024):", ", ".join(f"{c} {names[c]}" for c in out["saturated"]))
print(f"Index computed for {idx['eti'].notna().sum()} of 73 barris = {E.coverage(idx):.0%} (Charter objective 4: >= 95%)")
print(f"Eligible for ranking: {int(idx['eti_eligible'].sum())} | benchmark for 'the city': {idx['benchmark'].dropna().iloc[0]}")
"""),
code("""
# ---- risk ranking (WBS 1.4.8): all eligible barris, and the 'emerging' view that leaves out already-saturated ones ----
cols = ["name", "eti", "pressure_z", "growth_z", "mix_z", "spillover_z", "visitor_pressure", "growth_pct", "is_saturated"]
view = idx.join(names.rename("name"))
print("Top 15 EMERGING (eligible, not in S):")
display(view[view.eti_eligible & ~view.is_saturated].nlargest(15, "eti")[cols].round(2))
print("Top 10 overall (index) and top 10 by current pressure (baseline):")
display(pd.DataFrame({"index top 10": [f"{c} {names[c]}" for c in obj["index_top"]],
                      "baseline top 10": [f"{c} {names[c]}" for c in obj["baseline_top"]]}))
"""),
code("""
# ---- weight check INSIDE 2023-2024 (Follow-up Register R2: test the weightings before the 2025 validation) ----
chk = P.run_weight_check(pop, tv, tc, flows_m, k=K, rule=HIT_RULE)
ct = chk["result"]["table"]
print("Train Jan-Jun 2024 (saturated set from 2023 only) -> test Jul-Dec 2024. Nothing dated 2025 is read in this cell.")
display(ct[ct.k == K][["method", "hits", "precision", "chance_hits", "spearman_vs_growth"]].round(2).reset_index(drop=True))
print("Equal weights stay the default unless the team decides otherwise and records it in the Follow-up Register BEFORE reading the 2025 validation below.")
"""),
code("""
# ---- 2025 validation (WBS 1.4.7) ----
t = res["table"]
print(f"Universe: {obj['universe_size']} barris with an index AND measurable 2025 growth; {obj['hits_in_universe']} are hits "
      f"(rule: {obj['hit_rule']}).  Chance would put ~{t.loc[t.k == K, 'chance_hits'].iloc[0]:.1f} hits in a random top {K}.")
display(t[t.k == K][["method", "hits", "precision", "chance_hits", "hypergeom_p", "spearman_vs_growth"]].round(2).reset_index(drop=True))
print("Sensitivity of the index-vs-baseline verdict to what counts as a 'hit':")
display(out["sensitivity"])
print("Charter objectives that the validation can check:")
print(f"  5 (critical) index precision@{K} = {obj['objective_5_index_precision']:.0%} vs baseline {obj['objective_5_baseline_precision']:.0%}"
      f" -> {'MET' if obj['objective_5_met'] else 'NOT met'}")
print(f"  4 coverage = {obj['objective_4_coverage']:.0%}")
print(f"  2 flagged emerging barris with real 2025 growth that were NOT in the 2024 top-10 pressure: "
      f"{len(obj['objective_2_hits_not_in_top10_pressure'])} (needs >= 3) -> {[names[c] for c in obj['objective_2_hits_not_in_top10_pressure']]}")
print(f"  1 flagged emerging barris outside Ciutat Vella: {len(obj['objective_1_flagged_outside_ciutat_vella'])} (needs >= 5)")
if MODE == "synthetic":
    print(f"[synthetic only] planted emerging barris in the emerging top 10: {len(set(obj['emerging_top']) & set(PLANTED_EMERGING))}/{len(PLANTED_EMERGING)}")
"""),
code("""
# ---- charts (emphasis style: one accent hue + neutral grey, hairline grid; numbers are in the tables above) ----
SURFACE, BLUE, GRAY = "#fcfcfb", "#2a78d6", "#898781"
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams["font.family"] = ["DejaVu Sans"]
def style(ax, grid_axis):
    ax.figure.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE); ax.tick_params(colors=GRAY, length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
short = lambda s: textwrap.shorten(s, 34, placeholder="...")

# 1) hit rate of the top-k: index vs baseline, with the chance level
ks = sorted(t.k.unique()); x = np.arange(len(ks)); w = 0.34
ei = [t[(t.method == "ETI (equal weights)") & (t.k == k)].precision.iloc[0] for k in ks]
bs = [t[(t.method.str.startswith("baseline")) & (t.k == k)].precision.iloc[0] for k in ks]
ch = [t[(t.method == "ETI (equal weights)") & (t.k == k)].chance_hits.iloc[0] / k for k in ks]
fig, ax = plt.subplots(figsize=(7, 4.4)); style(ax, "y")
ax.bar(x - w / 2, ei, w, color=BLUE, label="Index (equal weights)"); ax.bar(x + w / 2, bs, w, color=GRAY, label="Baseline: current pressure")
for xi, c in zip(x, ch): ax.hlines(c, xi - 0.45, xi + 0.45, color=INK2, linestyle=(0, (3, 2)), linewidth=1)
ax.plot([], [], color=INK2, linestyle=(0, (3, 2)), label="Random top-k")
ax.set_xticks(x); ax.set_xticklabels([f"top {k}" for k in ks]); ax.set_ylim(0, 1.05)
ax.set_ylabel("share of the top-k with real 2025 growth", color=INK2, fontsize=9)
ax.set_title(f"Does the index beat the baseline? ({MODE} data, hit = {obj['hit_rule']})", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/validation_precision.png", dpi=160, facecolor=SURFACE); plt.show()

# 2) top-15 emerging barris
top = view[view.eti_eligible & ~view.is_saturated].nlargest(15, "eti").iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5.4)); style(ax, "x")
ax.barh([short(n) for n in top["name"]], top["eti"], height=0.55, color=BLUE)
ax.set_xlabel("Emerging Touristification Index (mean of four z-scores)", color=INK2, fontsize=9)
ax.set_title(f"Top 15 emerging barris, not already saturated ({MODE} data)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/eti_top15_emerging.png", dpi=160, facecolor=SURFACE); plt.show()
"""),
code("""
# ---- neighbourhood clusters (WBS 1.4.9): which barris behave alike? (for profile sheets, not for ranking) ----
import clusters as CL
cl = CL.cluster_barris(idx)
print(cl["quality"])
print("Choice of k (silhouette = separation, stability = same clusters on resampled data; chosen among the stable k):")
display(cl["k_table"].round(2))
prof = cl["profiles"]
display(prof)
for c, ex in CL.closest_to_centre(idx, cl, names).items():
    print(f"cluster {c} ({prof.loc[c, 'label']}), closest to the centre: " + "; ".join(ex))
"""),
code("""
# one panel per cluster: mean z-score of the four components; accent = the components that name the cluster (|z| >= 0.5)
feats, labels = cl["features"], {"pressure_z": "pressure", "growth_z": "growth", "mix_z": "mix", "spillover_z": "spillover"}
kk = len(prof)
fig, axes = plt.subplots(1, kk, figsize=(3.2 * kk, 3.6), sharex=True, sharey=True)
axes = np.atleast_1d(axes)
lim = max(1.0, float(np.nanmax(np.abs(prof[feats].to_numpy()))) * 1.25)
for ax, (c, r) in zip(axes, prof.iterrows()):
    style(ax, "x")
    vals = r[feats].astype(float).to_numpy()[::-1]
    strong = np.abs(vals) >= 0.5
    ax.barh(range(len(feats)), vals, height=0.34, color=[BLUE if s_ else GRAY for s_ in strong])
    for yi, (v, s_) in enumerate(zip(vals, strong)):
        if s_: ax.text(v + (0.08 if v >= 0 else -0.08), yi, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", color=INK2, fontsize=8)
    ax.axvline(0, color=BASE, linewidth=1)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels([labels[f] for f in feats][::-1])
    ax.set_xlim(-lim, lim)
    ax.set_title(f"Cluster {c}  (n={int(r['n'])})\\n" + textwrap.fill(r["label"], 30), loc="left", color=INK, fontsize=9)
fig.suptitle(f"What defines each cluster ({MODE} data): mean z-score of the four components", x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/clusters_profiles.png", dpi=160, facecolor=SURFACE); plt.show()
"""),
code("""
# ---- risk map (WBS 1.5.4): risk level of every barri. Levels come from the index rank among barris that are rated and NOT already saturated ----
import riskmap as RM
levels = RM.risk_levels(idx)
if os.path.exists(GEOMETRY_PATH):
    geo, schematic = RM.load_geometry(GEOMETRY_PATH), False
else:
    geo, schematic = RM.fake_geometry(names), True
    print(f"No geometry file at {GEOMETRY_PATH}: drawing a schematic grid. Download the barri boundaries from Open Data BCN to get the real map.")
label = list(view[view.eti_eligible & ~view.is_saturated].nlargest(5, "eti").index)
fig = RM.draw(geo, levels, f"Emerging touristification risk by barri ({MODE} data)", label=label, schematic=schematic)
fig.savefig(f"{OUT_DIR}/risk_map.png", dpi=160, facecolor=RM.SURFACE); plt.show()
print(levels.value_counts().reindex(RM.ORDER).to_string())
"""),
code("""
# ---- export ----
view.reset_index().to_csv(f"{OUT_DIR}/eti_index_v0.1.csv", index=False)
t.to_csv(f"{OUT_DIR}/validation_table_v0.1.csv", index=False)
levels.to_frame().join(names.rename("name")).reset_index().to_csv(f"{OUT_DIR}/risk_levels_v0.1.csv", index=False)
cl["assignments"].join(names.rename("name")).reset_index().to_csv(f"{OUT_DIR}/clusters_v0.1.csv", index=False)
prof.to_csv(f"{OUT_DIR}/cluster_profiles_v0.1.csv")
out["sensitivity"].to_csv(f"{OUT_DIR}/validation_rule_sensitivity_v0.1.csv", index=False)
json.dump({k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in obj.items()},
          open(f"{OUT_DIR}/validation_objectives_v0.1.json", "w"), indent=2, default=str)
print("written:", sorted(os.listdir(OUT_DIR)))
"""),
md("""
## Read this before quoting any number

1. **Eight months, about 60 eligible barris, k = 10.** One hit moves precision by 10 points. A one- or two-hit gap between index and
   baseline is inside the noise; `hypergeom_p` only says how unlikely the hits are for a *random* top 10, not index vs baseline.
2. **"Real growth" is a definition, not a fact.** The top-quartile rule is our choice; the sensitivity table shows whether the verdict survives
   a looser or stricter rule. Agree the rule with the mentor *before* reading the real result, then do not change it.
3. **Weights are fixed (equal).** The variants in the validation table are for reporting what each component adds, not for picking the
   best one on 2025: that would tune on the test set.
4. **Suppressed segments (NA, <15 visitors)** make small barris' visitor counts lower bounds; months with fewer than 3 of 5 segments are not compared.
5. **The truth is built from the same visitor-pressure measure** as one of the inputs (growth). A growth-only variant will therefore look good
   by construction; the honest question is what the *other* components add.
6. **Saturated areas are in the first ranking** (pressure is a component) and out of the second (`emerging_rank`); the baseline is compared in the first.
"""),
]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, "05_index_and_validation.ipynb")
print("notebook written")
