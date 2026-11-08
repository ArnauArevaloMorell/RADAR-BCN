import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nbf.v4.new_markdown_cell(s.strip("\n"))
code = lambda s: nbf.v4.new_code_cell(s.strip("\n"))

nb.cells = [
md("""
# 04 · Spillover indicator (WBS 1.4.4) · v0.1 draft

**Owner:** Arnau Arevalo · **Due:** 13/11/2026 · **Feeds:** composite index (1.4.6), clusters (1.4.9), risk map (1.5.4)

**Question:** which neighbourhoods receive a *growing share of their inbound trips from already-saturated areas*?
That is the early sign that visitor pressure is spilling over, before the neighbourhood itself is saturated.

For destination *j* and month *m*:
`spill_share = trips from the saturated set S into j / all trips into j` ·
growth is always **same month, previous year** (removes seasonality) and **relative to the city**.
The output `spillover_z` is a robust z-score (median/MAD) of that relative growth, window-averaged.

> **Confidentiality.** `MODE = "synthetic"` needs no Telefónica file. `MODE = "real"` reads only from
> `data/telefonica/` (gitignored). Telefónica data must never be committed or shared outside the team (risk R10).
"""),
code("""
# ---- CONFIG ------------------------------------------------------------------------------------
MODE = "synthetic"      # "synthetic" = test data, no confidential files | "real" = Telefonica mobility (aggregated)

POP_PATH     = "data/public/Padro_population_by_neighbourhood_2023_2025.csv"   # public (Open Data BCN)
REAL_MONTHLY = "data/telefonica/mobility_monthly_od.csv"      # written by aggregate_mobility.py - restricted, never commit
SEGMENTS     = ("Internacional", "Nacional", "Regional")      # visitors only. Add "Residente" for the sensitivity run

REFERENCE_MONTHS = ("2023-01-01", "2024-12-01")   # defines 'already saturated'. NO 2025 data here (no look-ahead)
WINDOW_MONTHS    = ("2024-01-01", "2024-08-01")   # indicator window: Jan-Aug 2024 vs Jan-Aug 2023
TARGET_MONTHS    = ("2025-01-01", "2025-08-01")   # only for the diagnostic below
K_SATURATED = 10
OUT_DIR = f"outputs/{MODE}"
"""),
code("""
import os, textwrap
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import spillover as sp
import telefonica_io as T
from make_synthetic import make_synthetic_flows, PLANTED_SATURATED, PLANTED_EMERGING

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.max_colwidth", 140)
pop = sp.load_population(POP_PATH)
names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
print(f"MODE={MODE} | population file: {pop.neighbourhood_code.nunique()} neighbourhoods, years {sorted(int(y) for y in pop.year.unique())}")
"""),
code("""
if MODE == "synthetic":
    raw = make_synthetic_flows(pop)
    fm = sp.monthly_flows(sp.standardise_flows(raw))
elif MODE == "real":
    if not os.path.exists(REAL_MONTHLY):
        raise FileNotFoundError(f"Run aggregate_mobility.py first; expected {REAL_MONTHLY} (restricted folder, never commit it).")
    fm = T.load_monthly_aggregate(REAL_MONTHLY, segments=SEGMENTS)
    raw = fm
    cov = pd.read_csv(REAL_MONTHLY.replace(".csv", "_coverage.csv"))
    print("months with missing days:", cov.loc[~cov["complete"], "ym"].tolist() or "none")
else:
    raise ValueError("MODE must be 'synthetic' or 'real'")

# ---- data-quality report (check this first on real data) ----
valid = set(sp.VALID_CODES)
months = pd.DatetimeIndex(sorted(fm["month"].unique()))
share_valid = (fm["origin"].isin(valid) & fm["dest"].isin(valid)).mean()
report = pd.Series({
    "rows (month x origin x dest)": len(fm),
    "months": f"{months.min():%Y-%m} to {months.max():%Y-%m} ({len(months)} found, 32 expected for Jan-2023..Aug-2025)",
    "distinct origins / dests": f"{fm.origin.nunique()} / {fm.dest.nunique()}",
    "rows with valid 01..73 codes": f"{share_valid:.1%}",
    "month-pairs with zero trips (daily flows <15 are 0)": f"{(fm.trips == 0).mean():.1%}",
    "visitor segments used": ", ".join(SEGMENTS) if MODE == "real" else "synthetic",
})
print(report.to_string())
assert share_valid >= 0.95, "Neighbourhood codes do not match 01..73: build/apply the code map (WBS 1.3.1, risk R3)."
fm = fm[fm["dest"].isin(valid)]
"""),
code("""
REF = pd.date_range(*REFERENCE_MONTHS, freq="MS")
WIN = pd.date_range(*WINDOW_MONTHS, freq="MS")
TGT = pd.date_range(*TARGET_MONTHS, freq="MS")

# 'Already saturated' = top-k by visitor pressure in the reference months (2023-2024 only).
# Provisional proxy: inbound trips per resident. When WBS 1.4.1 exists, pass visitor_pressure=<its table>.
saturated = sp.pick_saturated(fm, pop, REF, k=K_SATURATED)
print("Saturated set S:", ", ".join(f"{c} {names[c]}" for c in saturated))
"""),
code("""
tbl = sp.add_yoy(sp.spillover_table(fm, pop, saturated))
summary = sp.summarise(tbl, WIN)
view = summary.join(names.rename("name"))[["name", "spillover_z", "spillover_rank", "rel_to_city_pp",
                                          "spill_share", "censoring_rate", "eligible"]]
print(f"Indicator computed for {summary.spillover_z.notna().sum()} of 73 neighbourhoods "
      f"({summary.spillover_z.notna().mean():.0%} coverage; Charter objective 4 needs >=95%)")
print(f"Eligible for ranking: {int(summary.eligible.sum())} (not saturated, population >= {sp.DEFAULT_MIN_POP:,}, censoring <= 50%)")
display(view[view.eligible].head(15).round(2))
"""),
code("""
# ---- diagnostic: does the indicator (window Jan-Aug 2024) rank the LATER growth (Jan-Aug 2025)? ----
# Target below is a PROVISIONAL proxy (inbound trips per resident). Replace with the real visitor-pressure
# growth from WBS 1.4.1/1.4.2 when available; the formal comparison with the baseline is WBS 1.4.7 (Pol).
target = sp.proxy_target_growth(fm, pop, TGT)
check = sp.signal_check(summary, target, k=10)
print(check)
if MODE == "synthetic":
    top10 = set(view[view.eligible].head(10).index)
    print(f"[synthetic only] planted emerging areas found in the top 10: {len(top10 & set(PLANTED_EMERGING))}/{len(PLANTED_EMERGING)}")
"""),
code("""
# ---- charts (emphasis style: one accent hue + neutral grey, hairline grid; the table above carries the numbers) ----
SURFACE, BLUE, GRAY = "#fcfcfb", "#2a78d6", "#898781"
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams["font.family"] = ["DejaVu Sans"]

def style(ax, grid_axis):
    ax.figure.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(colors=GRAY, length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8); ax.set_axisbelow(True)

short = lambda s: textwrap.shorten(s, 34, placeholder="...")

# 1) ranked horizontal bars, one hue
top = view[view.eligible].head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5.4))
style(ax, "x")
ax.barh([short(n) for n in top["name"]], top["spillover_z"], height=0.55, color=BLUE)
ax.set_xlabel("spillover_z  (robust z-score of relative growth in saturated-area share)", color=INK2, fontsize=9)
ax.set_title(f"Top 15 neighbourhoods by spillover signal ({MODE} data)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/spillover_top15.png", dpi=160, facecolor=SURFACE); plt.show()

# 2) signal vs later growth: top 10 by indicator in accent, others grey
d = view[view.eligible].join(target.rename("target")).dropna(subset=["target"])
hi = d["spillover_rank"] <= 10
fig, ax = plt.subplots(figsize=(7, 4.8))
style(ax, "both")
ax.scatter(d.loc[~hi, "spillover_z"], d.loc[~hi, "target"], s=64, color=GRAY, edgecolor=SURFACE, linewidth=1.5,
           label="other neighbourhoods", zorder=3)
ax.scatter(d.loc[hi, "spillover_z"], d.loc[hi, "target"], s=64, color=BLUE, edgecolor=SURFACE, linewidth=1.5,
           label="top 10 by spillover_z", zorder=4)
for code, r in d[hi].nlargest(3, "spillover_z").iterrows():
    ax.annotate(short(r["name"]), (r["spillover_z"], r["target"]), xytext=(6, 6), textcoords="offset points",
                color=INK2, fontsize=8)
ax.set_xlabel("spillover_z (training window)", color=INK2, fontsize=9)
ax.set_ylabel("later growth in inbound trips per resident, % (provisional proxy)", color=INK2, fontsize=9)
ax.set_title(f"Does the signal anticipate later growth? Spearman {check['spearman']:.2f}", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/spillover_signal_vs_growth.png", dpi=160, facecolor=SURFACE); plt.show()
"""),
code("""
# ---- export for WBS 1.4.6 (composite index) ----
out = summary.join(names.rename("name")).reset_index()
out.to_csv(f"{OUT_DIR}/spillover_indicator_v0.1.csv", index=False)
tbl.to_csv(f"{OUT_DIR}/spillover_monthly_v0.1.csv", index=False)
pd.DataFrame({"saturated_code": saturated, "name": names.reindex(saturated).values}).to_csv(f"{OUT_DIR}/saturated_set_v0.1.csv", index=False)
print("written:", sorted(os.listdir(OUT_DIR)))
"""),
md("""
## Limits and open questions (see README for the full list)

1. **Who is "saturated"?** A per-resident ranking is size-biased (large areas such as Sagrada Família can lose their slot to mid-size ones). Decide the rule with the team/mentor; `pick_saturated(..., visitor_pressure=...)` or a hand-validated list both plug in.
2. **Trips are not visitors.** The mobility file has a visitor segment (`origen`: Internacional / Nacional / Regional / Residente), so we keep non-residents only. A Regional or Nacional trip starting in a saturated barrio is a visitor who is *in* that barrio; it can still be a day-tripper, not a tourist. Re-run with `"Residente"` added to `SEGMENTS` as a sensitivity check.
3. **Censoring.** Flows < 15 are published as 0 **per day and per segment**, and the file is daily, so summing a month loses every small daily flow and the loss is larger when three segments are summed. Small destination barrios are the most affected: watch `censoring_rate`; it is why heavily censored areas are not ranked.
4. **Coverage.** `spillover_z` is computed for every area with data, but only `eligible` areas are ranked.
5. **Proxy target.** The signal check uses inbound trips per resident; swap in the real visitor-pressure growth.
"""),
]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, "04_spillover_indicator.ipynb")
print("notebook written")
