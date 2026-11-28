"""Builds 07_event_impact.ipynb (no nbformat needed). Run: python build_notebook_07.py"""
import json, uuid

def md(s): return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

C = []
C.append(md("""
# 07 · Event impact: how much does one dated event move visitors in its barri, and in the others?

**Question.** For an event on known dates at a known venue: by how much do daily visitors per resident rise in the host barri,
and how far does that rise reach into the neighbouring barris? (Replaces the "which barris are emerging" framing; builds on the
daily tables and day catalogue of `periods.py`.)

**Design (fixed before looking at any real result).**
1. *Effect* = log of visitors per resident on the event days over **weekday-matched ordinary days around the event** (within the same season: Festa de Gràcia is compared with other summer days, not with April; holidays and other events are left out of the reference).
2. *Baseline* = the same barri's own reference days, then minus a **benchmark**: `remote` (barris more than 5 km from the venue, primary) or `city` (the whole-city series, sensitivity; it contains the event itself, so it pushes distant barris negative).
3. *Placebo*: the same statistic on pseudo-events of the same length and starting weekday, taken from ordinary days of that season. An effect counts as seen only if it stands out from them (`p = (1 + #placebo ≥ observed) / (1 + #placebo)`; with 30 placebos the smallest possible p is 0.03).
4. *Reach*: effect by distance from the venue (host, ≤ 1 km, 1–2.5, 2.5–5, > 5 km), and a one-parameter decay curve `c + a·exp(−d/λ)` as a summary (exploratory).
5. *Repeat*: recurring events (Primavera 2023/24/25): is the host effect stable, and the spatial pattern too?
6. *Flows* (if the daily mobility file exists): extra trips from other barris **into** the host and from the host **out to** the others.

**What this notebook does not claim.** It measures association in time and space (visitors present, not who went to the event), it
cannot separate two events on the same days, and the venue list is only as good as `data/public/event_register.csv`
(coordinates there are approximate and marked `verify`). In `synthetic` mode every effect is **planted**: it proves the code,
not Barcelona. No visitor or trip counts are printed or saved (risk R10): outputs are log ratios, shares and p-values.

**Additional data that would sharpen it** (none is required to run): exact venue coordinates and the attendance per day
(organiser / Ajuntament); more dated events with venues (football matches at Camp Nou, concerts at Palau Sant Jordi, fairs);
the T3 weekly overnight stays already in the Telefónica delivery (spillover into hotels for week-long events);
weather and strike days as confounders; the registry of tourist accommodation to explain *why* a neighbour gains.
"""))

C.append(code('''
import sys, json, time
from pathlib import Path
sys.path.insert(0, ".")                      # run from the pack's root folder
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon as MplPolygon

import codes as C
import events as EV
import periods as PR
import spillover as sp
import tourism as TM

MODE = "synthetic"                           # "synthetic" (FAKE, planted effects) or "real" (confidential, local only)
VISITORS = "all"                             # all | no_regional | international | overnight  (periods.VISITOR_FILTERS)
PRIMARY_BENCHMARK = "remote"                 # remote | city  (the other one is run as a sensitivity)
PARAMS = dict(ref_days=35, min_window_coverage=0.8, n_placebo=30, min_placebo=10,
              ring_edges_km=list(EV.RING_EDGES_KM), hit_p=0.10, seed=11)
MAP_WINDOWS = ["primavera_2024", "festa_gracia_2024", "mwc_2024", "sonar_2024"]   # figures 3-5 (those that exist)

base = PR.load_config("periods_config.json")
PATHS = dict(base["paths"], register="data/public/event_register.csv", geometry="data/public/barris.geojson")
OUT = Path("outputs") / MODE / "events"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "prespecified_params.json").write_text(json.dumps(
    {"mode": MODE, "visitors": VISITORS, "primary_benchmark": PRIMARY_BENCHMARK, **PARAMS,
     "note": "decided before reading any real result; change only with a Follow-up Register entry"}, indent=2))

SYN = MODE == "synthetic"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"          # validated categorical slots 1-3
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])   # blue = fewer, grey = no change, red = more
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

def show(df): print(df.to_string(index=False))
def save_fig(fig, name):
    if SYN:
        fig.text(0.5, 0.5, "SYNTHETIC DATA - code check only", ha="center", va="center", fontsize=26, color="#000000", alpha=0.07, rotation=25)
    fig.savefig(OUT / "figures" / name, dpi=150, bbox_inches="tight"); plt.show()
pct = lambda x: (np.exp(x) - 1) * 100
print(f"mode = {MODE} | outputs -> {OUT}")
'''))

C.append(md("## 1 · Inputs"))
C.append(code('''
pop = sp.load_population(PATHS["population"])
names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
cal = PR.load_calendar(base["calendar"])
geo = EV.load_geometry(PATHS["geometry"])
reg = EV.load_register(PATHS["register"])

planted = None
if SYN:
    import make_synthetic_events as ME
    PATHS.update({k: v for k, v in ME.write_synthetic_events(OUT / "_inputs", pop, cal, geo, reg).items() if k != "planted"})
    planted = ME.make_events_daily.__globals__["PLANTS"]
    print("NOTE: synthetic data has PLANTED effects (keys:", ", ".join(planted), "); Sonar is the negative control.")

missing = [f"{k}: {PATHS[k]}" for k in ("tourism_zip", "codemap") if not Path(PATHS[k]).exists()]
if missing:
    raise FileNotFoundError("missing inputs (see README, 'critical periods'):\\n  " + "\\n  ".join(missing))
cmap = C.load_codemap(PATHS["codemap"])
tb = PR.filter_visitors(TM.load_barrio_day(PATHS["tourism_zip"], cmap), VISITORS)
tc = PR.filter_visitors(TM.load_city_day(PATHS["tourism_zip"]), VISITORS)
b, c = PR.daily_panel(tb, tc, pop)
cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
od = None
if Path(PATHS["mobility_daily"]).exists():
    from aggregate_mobility_daily import load_daily_od
    od = load_daily_od(PATHS["mobility_daily"], base["mobility_segments"])
latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
eligible = sorted(latest[latest >= sp.DEFAULT_MIN_POP].index)          # R9: < 5,000 residents never summarised in rings

dq = {"first_day": f"{b['day'].min():%Y-%m-%d}", "last_day": f"{b['day'].max():%Y-%m-%d}", "barris": int(b["barrio"].nunique()),
      "eligible_barris_R9": len(eligible), "segment_rows_suppressed_share": round(float(tb["visitors"].isna().mean()), 4),
      "daily_mobility_available": od is not None}
print(json.dumps(dq, indent=1))
(OUT / "tables" / "data_quality.json").write_text(json.dumps(dq, indent=1))
'''))

C.append(md("""
## 2 · Which events can be analysed?
Only events with a venue in the register. **City-wide events without a venue** (Sant Joan, Mercè) are listed but not analysed: with no
place there is no distance. `scope_check` compares the calendar's barri with the barri that contains the venue point; a
MISMATCH means the coordinates or the calendar are wrong, so fix that before reading any effect. A venue within 300 m of a barri
boundary is flagged: the host assignment is then fragile, and the first ring (≤ 1 km) matters as much as the host.
"""))
C.append(code('''
inst = EV.event_instances(cal, reg, geo)
inst["analysable"] = inst["lat"].notna()
show(inst[["window", "name", "start", "end", "n_days", "venue", "venue_status", "host", "scope", "scope_check", "check"]]
     .assign(start=lambda d: d["start"].dt.date, end=lambda d: d["end"].dt.date))
inst.drop(columns=["lat", "lon"]).to_csv(OUT / "tables" / "event_instances.csv", index=False)
print("\\nnot analysed (no venue):", ", ".join(sorted(inst.loc[~inst["analysable"], "key"].unique())) or "none")
print("calendar rows still marked 'verify':", ", ".join(sorted(inst.loc[inst["check"] == "verify", "key"].unique())) or "none")
'''))

C.append(md("""
## 3 · Effect, placebo and rings
Both benchmarks are run; `PRIMARY_BENCHMARK` is the one to quote, the other is the sensitivity. *excess* = observed − median of the
placebo windows for the same barri or ring (log scale; shown as % above ordinary days).
"""))
C.append(code('''
t0 = time.time()
R = {}
for bm in ("remote", "city"):
    R[bm] = EV.run_events(b, c, cat, inst[inst["analysable"]], geo, eligible, dict(base, **PARAMS, benchmark=bm), seed=PARAMS["seed"])
    for k in ("summary", "rings", "units", "decay"):
        R[bm][k].to_csv(OUT / "tables" / f"event_{k}_{bm}.csv", index=False)
    EV.pooled_rings(R[bm]["rings"]).round(4).to_csv(OUT / "tables" / f"pooled_rings_{bm}.csv")
print(f"done in {time.time() - t0:.0f} s")

P = R[PRIMARY_BENCHMARK]
host = P["summary"].dropna(subset=["host_observed"]).assign(
    host_name=lambda d: d["host"].map(names), effect_pct=lambda d: pct(d["host_observed"]).round(1),
    placebo_p95_pct=lambda d: pct(d["host_null_p95"]).round(1), p=lambda d: d["host_p_value"].round(3))
print(f"\\n=== Host-barri effect (benchmark: {PRIMARY_BENCHMARK}; % above weekday-matched ordinary days, beyond the benchmark) ===")
show(host[["window", "host", "host_name", "effect_pct", "placebo_p95_pct", "p", "n_placebo", "scope_check"]])
print(f"\\nsmallest attainable p with {PARAMS['n_placebo']} placebos = {1 / (1 + PARAMS['n_placebo']):.3f}; "
      "several instances are tested, so read a lone p near 0.10 as suggestive, not as a finding.")

print("\\n=== Reach: median excess by ring, across all analysed instances ===")
pooled = EV.pooled_rings(P["rings"]).round(3)
show(pooled.reset_index())
print("\\n=== Sensitivity: same table with the city benchmark ===")
show(EV.pooled_rings(R["city"]["rings"]).round(3).reset_index())
'''))

C.append(md("## 4 · Figures"))
C.append(code('''
# Fig 1 - host effect against the placebo band
h = host.sort_values(["key", "year"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(h) + 1.4))
for i, r in h.iterrows():
    ax.plot([pct(r["host_null_median"]), r["placebo_p95_pct"]], [i, i], color=GREY, lw=4, solid_capstyle="round", zorder=1)
    ax.scatter(r["effect_pct"], i, s=46, facecolor=BLUE if r["p"] <= PARAMS["hit_p"] else "#fcfcfb", edgecolor=BLUE, lw=1.6, zorder=3)
    ax.text(max(r["effect_pct"], r["placebo_p95_pct"]) + 3, i, f"{r['effect_pct']:+.0f}%  (p={r['p']:.2f})", va="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(h))); ax.set_yticklabels([f"{r['window']}  ·  {str(r['host_name'])[:24] + ('…' if len(str(r['host_name'])) > 24 else '')}" for _, r in h.iterrows()])
ax.invert_yaxis(); ax.axvline(0, color=GREY, lw=0.8)
ax.set_xlabel("visitors per resident on event days, % above ordinary days (beyond the benchmark)")
ax.set_title("Host barri: observed effect vs placebo windows (grey = placebo median to 95th pct)", loc="left", fontsize=10, color=INK)
ax.grid(axis="y", visible=False)
save_fig(fig, "fig1_host_effect_vs_placebo.png")
'''))
C.append(code('''
# Fig 2 - reach by distance ring, one panel per event; filled marker = p <= hit_p against the placebo band
rg = P["rings"].merge(P["summary"][["window", "key", "year"]], on="window")
keys = [k for k in rg["key"].unique()]
yc = {y: col for y, col in zip(sorted(rg["year"].unique()), (BLUE, ORANGE, AQUA))}
fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.4), sharey=True, squeeze=False)
for ax, k in zip(axes[0], keys):
    for y, g in rg[rg["key"] == k].groupby("year"):
        g = g.set_index("ring").reindex(EV.RING_ORDER).dropna(subset=["excess"])
        x = [EV.RING_ORDER.index(r) for r in g.index]
        ax.plot(x, pct(g["excess"]), color=yc[y], lw=1.6)
        ax.scatter(x, pct(g["excess"]), s=34, zorder=3, facecolor=[yc[y] if p <= PARAMS["hit_p"] else "#fcfcfb" for p in g["p_value"]], edgecolor=yc[y], lw=1.4)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(range(5)); ax.set_xticklabels(["host", "<=1", "1-2.5", "2.5-5", ">5 km"], fontsize=8)
    ax.set_title(k, loc="left", fontsize=9, color=INK)
axes[0, 0].set_ylabel("excess over placebo, %")
for y, col in yc.items(): axes[0, -1].plot([], [], color=col, lw=1.6, label=str(y))
axes[0, -1].legend(frameon=False, fontsize=8, title="year", title_fontsize=8, loc="upper right")
fig.suptitle(f"How far the effect reaches (benchmark: {PRIMARY_BENCHMARK}; filled = stands out from placebo, p <= {PARAMS['hit_p']})", x=0.01, y=1.06, ha="left", fontsize=10, color=INK)
save_fig(fig, "fig2_reach_by_distance_ring.png")
'''))
C.append(code('''
# Fig 3 - map of the effect around the venue (excess over placebo, log scale, centred on 0)
U = P["units"]
wins = [w for w in MAP_WINDOWS if w in set(U["window"])]
if wins:
    fig, axes = plt.subplots(1, len(wins), figsize=(4.0 * len(wins), 4.3), squeeze=False)
    for ax, w in zip(axes[0], wins):
        u = U[U["window"] == w].set_index("barri")
        ev = inst[inst["window"] == w].iloc[0]
        norm = TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5)
        for code, rings in geo.rings.items():
            val = u["excess"].get(code, np.nan)
            ok = bool(u["eligible"].get(code, False)) or bool(u["host"].get(code, False))
            fc = DIV(norm(np.clip(val, -0.5, 0.5))) if pd.notna(val) and ok else "#e9e8e4"
            for r in rings:
                ax.add_patch(MplPolygon(r, closed=True, fc=fc, ec="#fcfcfb", lw=0.5))
        ax.scatter([ev["lon"]], [ev["lat"]], marker="*", s=160, color=INK, edgecolor="#fcfcfb", lw=0.8, zorder=5)
        allp = np.vstack([r for v in geo.rings.values() for r in v]); ax.set_xlim(allp[:, 0].min(), allp[:, 0].max()); ax.set_ylim(allp[:, 1].min(), allp[:, 1].max())
        ax.set_aspect(1 / np.cos(np.radians(geo.lat0))); ax.set_axis_off(); ax.grid(False)
        ax.set_title(w, loc="left", fontsize=9, color=INK)
    sm = plt.cm.ScalarMappable(cmap=DIV, norm=TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5))
    cb = fig.colorbar(sm, ax=axes[0].tolist(), shrink=0.6, pad=0.01); cb.set_label("excess over placebo (log); 0.4 = +49%", fontsize=8)
    fig.suptitle("Where the extra visitors are (star = venue; grey = under 5,000 residents, not summarised)", x=0.01, y=1.06, ha="left", fontsize=10, color=INK)
    save_fig(fig, "fig3_event_effect_map.png")
'''))
C.append(code('''
# Fig 4 - decay with distance for the same events (non-host eligible barris), with the fitted curve (exploratory)
if wins:
    fig, axes = plt.subplots(1, len(wins), figsize=(3.6 * len(wins), 3.3), sharey=True, squeeze=False)
    D = P["decay"].set_index("window")
    for ax, w in zip(axes[0], wins):
        u = U[(U["window"] == w) & U["eligible"] & ~U["host"].astype(bool)]
        ax.scatter(u["dist_km"], pct(u["excess"]), s=14, color=BLUE, alpha=0.7, edgecolor="none")
        hh = U[(U["window"] == w) & U["host"].astype(bool)]
        if len(hh): ax.scatter([0], pct(hh["excess"]), s=50, color=ORANGE, zorder=4)
        d = D.loc[w]
        if pd.notna(d["a"]):
            xs = np.linspace(0, max(u["dist_km"].max(), 1), 100)
            ax.plot(xs, pct(d["intercept"] + d["a"] * np.exp(-xs / d["lambda_km"])), color=INK, lw=1.4)
            ax.text(0.97, 0.95, f"λ = {d['lambda_km']:.1f} km\\nR² = {d['r2']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        ax.axhline(0, color=GREY, lw=0.8); ax.set_title(w, loc="left", fontsize=9, color=INK); ax.set_xlabel("km from venue")
    axes[0, 0].set_ylabel("excess over placebo, %")
    fig.suptitle("Decay with distance (orange = host; line = c + a·exp(-d/λ), exploratory)", x=0.01, y=1.06, ha="left", fontsize=10, color=INK)
    save_fig(fig, "fig4_decay_with_distance.png")
'''))

C.append(md("""
## 5 · Is it repeatable, and where do the extra trips come from?
*Repeatability*: Spearman correlation between years of the barri-level excess (host left out). A recurring event with a stable
footprint gives a clearly positive value; a value near 0 means the pattern is noise. *Flows* use the daily mobility file when it exists:
share of the extra trips **into** the host by ring of origin, and **out of** the host by ring of destination (pairs under 15 trips per ordinary day are dropped).
"""))
C.append(code('''
rep = EV.repeatability(P["units"], P["summary"]).round(3)
print("=== Repeatability of the spatial pattern across years ===")
show(rep) if len(rep) else print("(no recurring event with enough barris)")
rep.to_csv(OUT / "tables" / "event_repeatability.csv", index=False)

if od is None:
    print("\\nNo daily mobility file: flows skipped (python aggregate_mobility_daily.py ... first).")
else:
    F = []
    for _, ev in inst[inst["analysable"] & inst["host"].notna()].iterrows():
        dist = EV.venue_distances(geo, ev["lat"], ev["lon"])
        F.append(EV.flow_effects(od, cat, ev, dist, dict(base, **PARAMS)))
    F = pd.concat([f for f in F if len(f)], ignore_index=True) if any(len(f) for f in F) else pd.DataFrame()
    F.round(3).to_csv(OUT / "tables" / "event_flows_by_ring.csv", index=False)
    print("\\n=== Flows (event windows of the latest year with data) ===")
    show(F[F["window"].str.endswith(("2024",))].round(3)) if len(F) else print("(no pair passed the volume floor)")
'''))
C.append(code('''
# Fig 5 - where the extra inbound trips to the host come from (share of extra trips by ring of origin)
if od is not None and len(F):
    fw = [w for w in MAP_WINDOWS if w in set(F["window"])]
    if fw:
        fig, axes = plt.subplots(1, len(fw), figsize=(3.4 * len(fw), 3.1), sharey=True, squeeze=False)
        for ax, w in zip(axes[0], fw):
            g = F[(F["window"] == w) & (F["direction"] == "to_host")].set_index("ring").reindex(EV.RING_ORDER[1:])
            ax.bar(range(4), g["share_of_extra_trips"].fillna(0) * 100, color=BLUE, width=0.6)
            ax.set_xticks(range(4)); ax.set_xticklabels(["<=1", "1-2.5", "2.5-5", ">5 km"], fontsize=8); ax.set_title(w, loc="left", fontsize=9, color=INK)
            ax.grid(axis="x", visible=False)
        axes[0, 0].set_ylabel("% of extra trips into the host")
        fig.suptitle("Origin of the extra trips into the host barri, by distance of origin", x=0.01, y=1.06, ha="left", fontsize=10, color=INK)
        save_fig(fig, "fig5_origin_of_extra_trips.png")
print("tables:", sorted(p.name for p in (OUT / "tables").glob("*.csv")))
'''))
C.append(md("""
## 6 · How to read it
* **Host effect** (fig 1): filled dot = clearly above the placebo band. With the `remote` benchmark the host number is the gain over barris far from the venue; with `city` it is smaller or larger depending on how much of the city series the event itself carries.
* **Reach** (figs 2–4): the first ring that is no longer above the placebo band is the practical reach of the event. The λ in fig 4 is a summary of that, not a test; compare it across years before trusting it.
* **Negative control**: Sónar (no planted effect in synthetic mode) should look like noise; in real mode, any event whose host barri does not stand out is a useful reference for how big "nothing" looks in the data.
* **Confidentiality**: everything saved here is ratios, shares and p-values; `outputs/real/` stays out of Git (risk R10).
* **Next datasets**: see the first cell. The cheapest improvement is exact venue coordinates plus attendance, so the effect can be expressed per 1,000 attendees.
"""))

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("07_event_impact.ipynb", "w"), indent=1, ensure_ascii=False)
print("wrote 07_event_impact.ipynb")
