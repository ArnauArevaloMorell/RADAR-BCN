"""RADAR-BCN | Who makes the crowd: everyone, residents, visitors from outside Barcelona, overnight tourists.

    python -m people.run                    # real: needs data/telefonica/mobility_daily_od.csv.gz (residents)
    python -m people.run --mode synthetic   # FAKE data with planted resident patterns

Rules: config/people_config.json (fixed before any real run). Writes outputs/<mode>/people/PEOPLE_SHEET.md (read first) and
people.json (read by the dashboard): who drives each peak, whether residents step aside when tourists arrive, 2023 to
2025 trends per group, and the event placebo test for residents and for everyone. Percentages, correlations and
p-values only (risk R10).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shared import codes as C
from events import model as EV
from shared import common as X
from people import model as PE
from shared import periods as PR
from events import run as RE
from shared import barris as sp
from shared import tourism as TM
from shared.common import committed_unchanged

ROOT = Path(__file__).resolve().parents[1]
pct = lambda v: (np.exp(v) - 1) * 100


def log(m=""):
    print(m, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    args = ap.parse_args()
    t0 = time.time()
    raw = (ROOT / "config" / "people_config.json").read_bytes()
    cfg, cfg_hash, clean = json.loads(raw), hashlib.sha256(raw).hexdigest(), committed_unchanged(ROOT / "config" / "people_config.json")
    ecfg = json.loads((ROOT / "config" / "event_config.json").read_text(encoding="utf-8"))
    base = PR.load_config(ROOT / "config" / "periods_config.json")
    paths = dict(base["paths"])
    syn = args.mode == "synthetic"
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(base["calendar"])
    out = ROOT / "outputs" / args.mode / "people"
    out.mkdir(parents=True, exist_ok=True)
    mob = ROOT / cfg["mobility_file"]
    if syn:
        from synthetic.daily_data import write_synthetic_daily
        paths.update(write_synthetic_daily(ROOT / "outputs" / "synthetic" / "forecast" / "_inputs", pop, cal))
        mob = Path(paths["mobility_daily"])
    if not mob.exists():
        log(f"Missing {mob}: residents come from the daily mobility tables. Make it once with\n"
            f"  python -m data_prep.aggregate_mobility_daily PATH_TO_MOBILITY_ZIP --out {cfg['mobility_file']}\n"
            "(PATH_TO_MOBILITY_ZIP = the Telefónica mobility delivery; the code map from data_prep/aggregate_mobility.py must exist).")
        sys.exit(1)
    log(f"Who makes the crowd · mode={args.mode} · config {cfg_hash[:12]}")
    cmap = C.load_codemap(paths["codemap"])
    tb, tc = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    od = pd.read_csv(mob, dtype={"origin": str, "dest": str})
    panels = PE.trip_panels(od, pop)
    panels["tourists"] = PR.daily_panel(PR.filter_visitors(tb, "overnight"), PR.filter_visitors(tc, "overnight"), pop)
    days = pd.DatetimeIndex(panels["tourists"][0]["day"].unique())
    cat = PR.day_catalogue(days, cal)
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    eligible = sorted(latest[latest >= sp.DEFAULT_MIN_POP].index)
    fj = ROOT / "outputs" / args.mode / "forecast" / "forecast.json"
    flagged = set((json.loads(fj.read_text(encoding="utf-8")).get("live") or {}).get("quality_flagged") or []) if fj.exists() else set()
    rated = [b for b in eligible if b not in flagged]
    wins = PR.windows(cal)
    U = PE.window_uplifts(panels, cat, wins, cfg["ref_days"], cfg["min_window_coverage"])
    dr = PE.drivers(U, rated)
    co = PE.crowding_out(U, rated)
    T = PE.trends(panels, rated)
    dp = PE.displacement(T)
    log(f"    peaks, crowding-out and trends in {time.time() - t0:.0f} s")

    # events, read on residents and on everyone (the local test of config/event_config.json, both directions)
    geo = EV.load_geometry(ROOT / "data" / "public" / "barris.geojson")
    reg = EV.load_register(ROOT / "data" / "public" / "event_register.csv")
    ev = RE.run_local(None, None, pop, cal, reg, geo, eligible, base, set(rated), ecfg,
                      vis_panels={g: panels[g] for g in ("residents", "everyone", "tourists") if g in panels})
    log(f"    events by group in {time.time() - t0:.0f} s")

    # sheet
    P = lambda v: f"{pct(v):+.0f}%" if v == v else "–"
    L = [f"# Who makes the crowd ({args.mode} data)", ""]
    if syn:
        L += ["> **SYNTHETIC DATA with planted resident patterns (Sant Joan at the beach, residents avoid saturated barris "
              "in summer). Nothing here is a finding.**", ""]
    L += [f"Rules: `config/people_config.json` fixed on {cfg['fixed_on']} (sha256 {cfg_hash[:12]}"
          + ("" if clean is None else ", unchanged since the last commit" if clean else ", **not committed or MODIFIED**") + "). "
          f"{len(rated)} rated barris. Each group against its own average day.", "",
          "## Who drives each peak (median rise over the rated barris, vs their ordinary days)", "",
          X.md_table(dr.assign(**{g: dr[g].map(P) for g in PE.GROUPS if g in dr}).rename(columns={"key": "peak"})), "",
          "## When tourists arrive, do residents step aside?", ""]
    if co.get("n"):
        L += [f"Mean Spearman across barris between the tourists' rise and the residents' rise, over {co['n']} peaks of 2024-2025: "
              f"**{co['mean']:+.3f}**, 90% interval [{co['ci90'][0]:+.3f}, {co['ci90'][1]:+.3f}] → "
              f"**{'SHOWN: residents step aside where tourists arrive' if co['ci90'][1] < 0 else 'not shown'}**.", ""]
    L += ["## 2023 → 2025 (January-August), vs the city", "",
          f"Barris where tourists rose at least 10% and residents' visits fell at least 10% (tourists in, residents out): "
          + (", ".join(f"{names.get(b, b)} (tourists {t:+.0f}%, residents {r:+.0f}%)" for b, t, r in dp.itertuples(index=False)) or "none") + ".", ""]
    tp = T.pivot_table(index="barri", columns="group", values="rel_change")
    if len(tp):
        top = tp.reindex(tp.get("tourists", pd.Series(dtype=float)).sort_values(ascending=False).index).head(12)
        L += [X.md_table(top.assign(barri=top.index.map(lambda b: names.get(b, b))).reset_index(drop=True)
                         .assign(**{g: top[g].map(P).to_numpy() for g in PE.GROUPS if g in top})[["barri"] + [g for g in PE.GROUPS if g in top]]), ""]
    L += ["## Events, read on residents and on everyone (local test of config/event_config.json, both directions)", ""]
    rows = []
    for k in sorted(set().union(*[set(v) for v in ev.values()]) if ev else []):
        r = {"event": k}
        for grp in ("residents", "everyone"):
            e = ev.get(grp, {}).get(k)
            r[grp] = "–" if e is None else e["verdict"] + (f" ({e['host_effect_pct']:+.0f}% at the venue)" if e["host_effect_pct"] is not None else "") \
                + (f"; fills {', '.join(names.get(b, b) for b in list(e['fills'])[:4])}" if e["fills"] else "") \
                + (f"; empties {', '.join(names.get(b, b) for b in list(e['empties'])[:4])}" if e["empties"] else "")
        rows.append(r)
    L += [X.md_table(pd.DataFrame(rows)) if rows else "none", "",
          "Percentages, correlations and p-values only; no visitor or trip counts. Derived from confidential data: share only "
          "as agreed (risk R10).", ""]
    (out / "PEOPLE_SHEET.md").write_text("\n".join(L), encoding="utf-8")
    (out / "people.json").write_text(json.dumps(X.to_jsonable({
        "mode": args.mode, "config_sha256": cfg_hash, "config_unchanged": clean,
        "drivers": {r["key"]: {g: round(float(pct(r[g])), 1) for g in PE.GROUPS if g in r and r[g] == r[g]} for _, r in dr.iterrows()},
        "crowding_out": co,
        "trends": {b: {g: round(float(pct(v)), 1) for g, v in row.items() if v == v} for b, row in tp.iterrows()},
        "displacement": dp.round(1).to_dict(orient="records"),
        "busy": {k: {g: {b: round(float(pct(v)), 0) for b, v in gg.groupby("barri")["uplift"].mean().items() if v == v}
                     for g, gg in kk.groupby("group")} for k, kk in U[U["barri"].isin(set(rated))].groupby("key")},
        "events": {grp: {k: {"verdict": e["verdict"], "host_effect_pct": e["host_effect_pct"], "fills": e["fills"], "empties": e["empties"],
                             "effect": e.get("effect", {}), "focus": e.get("focus", []), "focus_label": e.get("focus_label", "")}
                         for k, e in v.items()} for grp, v in ev.items()},
        "runtime_s": round(time.time() - t0, 1)}), indent=2), encoding="utf-8")
    if co.get("n"):
        log(f"Residents vs tourists across barris: {co['mean']:+.3f} [{co['ci90'][0]:+.3f}, {co['ci90'][1]:+.3f}]")
    st = ev.get("tourists", {}).get("sant_joan")
    if st:
        log(f"Sant Joan, overnight tourists: {st['verdict']}" + (f"; fills {', '.join(names.get(b, b) for b in list(st['fills'])[:8])}" if st["fills"] else ""))
    sj = ev.get("residents", {}).get("sant_joan")
    if sj:
        log(f"Sant Joan, residents: {sj['verdict']}" + (f"; fills {', '.join(names.get(b, b) for b in sj['fills'])}" if sj["fills"] else "")
            + (f"; empties {', '.join(names.get(b, b) for b in sj['empties'])}" if sj["empties"] else ""))
    log(f"Done in {time.time() - t0:.0f} s. Read {out / 'PEOPLE_SHEET.md'}")
    if not syn:
        log("Derived from confidential Telefonica data: share it only as agreed (risk R10).")


if __name__ == "__main__":
    main()
