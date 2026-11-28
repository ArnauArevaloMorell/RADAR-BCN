"""RADAR-BCN | Event footprints caused by the event: which barris does each event really fill?

    python run_events.py                    # real data, locally only (risk R10)
    python run_events.py --mode synthetic   # FAKE data with PLANTED effects (Sonar = negative control)

Rules: event_config.json (fixed before any real run). Method: events.analyse_event (placebo pseudo-events).
Writes outputs/<mode>/events_product/EVENTS_SHEET.md (read first), events.json and tables/: log ratios, percentages and
p-values only, no visitor counts. The dashboard's Events tab reads events.json.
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

import codes as C
import events as EV
import iteration3 as X
import periods as PR
import spillover as sp
import tourism as TM
from run_forecast import committed_unchanged

ROOT = Path(__file__).resolve().parent
pct = lambda v: (np.exp(v) - 1) * 100


def log(m=""):
    print(m, flush=True)


def analyse_all(b, c, cat, inst, geo, eligible, base, cfg) -> pd.DataFrame:
    """One row per (edition, barri): effect, placebo median, excess, p-value; every edition in the data range."""
    rng = np.random.default_rng(cfg["seed"])
    params = {k: cfg[k] for k in ("ref_days", "min_window_coverage", "n_placebo", "min_placebo")}
    params["ring_edges_km"] = list(EV.RING_EDGES_KM)
    rows, status = [], []
    for _, ev in inst.iterrows():
        dist = EV.venue_distances(geo, ev["lat"], ev["lon"]) if pd.notna(ev["lat"]) else None
        res = EV.analyse_event(b, c, cat, ev, dist, eligible, dict(base, **params, benchmark=cfg["benchmark"] if dist is not None else "city"), rng)
        status.append({"window": ev["window"], "key": ev["key"], "status": res["status"], "n_placebo": res.get("n_placebo", 0)})
        u = res.get("units")
        if u is None or res["status"] != "ok":
            continue
        u = u.assign(window=ev["window"], key=ev["key"], year=int(ev["year"]), host_barri=ev["host"] if pd.notna(ev["host"]) else "",
                     benchmark=res["benchmark"])
        if "host" not in u:
            u["host"] = False
        rows.append(u[["window", "key", "year", "barri", "host", "host_barri", "benchmark", "rel_uplift", "null_median",
                       "excess", "p_value", "null_p95", "n_placebo"]])
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(status)


def trim_holidays(inst: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Public holidays at either end of an event are trimmed off its window (placebo days are never holidays)."""
    hol = set(pd.concat([pd.Series(pd.date_range(r.start, r.end)) for r in cal[cal["kind"] == "holiday"].itertuples()]))
    inst = inst.copy()
    orig = inst[["start", "end"]].copy()
    for i, r in inst.iterrows():
        s, e = r["start"], r["end"]
        while s <= e and s in hol:
            s += pd.Timedelta(days=1)
        while e >= s and e in hol:
            e -= pd.Timedelta(days=1)
        if s <= e:
            inst.at[i, "start"], inst.at[i, "end"] = s, e
    inst["trimmed"] = (inst["start"] != orig["start"]) | (inst["end"] != orig["end"])
    inst["n_days"] = (inst["end"] - inst["start"]).dt.days + 1
    return inst


def footprints(U: pd.DataFrame, inst: pd.DataFrame, rated: set, cfg: dict) -> dict:
    """Per event key: host verdict, footprint barris (rule fixed in event_config.json), effect per barri."""
    out = {}
    hp = cfg["hit_p"]
    meta = inst.drop_duplicates("key").set_index("key")
    for key, g in U.groupby("key"):
        eds = sorted(g["window"].unique())
        g = g.assign(hit=(g["excess"] > 0) & (g["p_value"] <= hp))
        per = g.groupby("barri").agg(n=("window", "nunique"), hits=("hit", "sum"), excess=("excess", "mean"))
        host = str(meta.loc[key, "host"]) if key in meta.index and pd.notna(meta.loc[key, "host"]) else ""
        hg = g[g["barri"] == host] if host else g.iloc[0:0]
        host_hits = int(hg["hit"].sum())
        if not host:
            verdict = "no venue"
        elif len(hg) >= 2:
            verdict = "caused" if host_hits >= 2 and host_hits > len(hg) / 2 else "not shown"
        else:
            verdict = "tentative" if host_hits == 1 else "not shown"
        big = per["excess"] >= np.log1p(cfg["min_effect_pct"] / 100)
        multi = len(eds) >= 2
        fp = per[(per["n"] >= 2) & (per["hits"] == per["n"]) & big & per.index.isin(rated)] if multi else per.iloc[0:0]
        tent = per[(per["n"] == 1) & (per["hits"] == 1) & big & per.index.isin(rated)] if not multi else per.iloc[0:0]
        out[key] = {"name": str(meta.loc[key, "name"]) if key in meta.index else key,
                    "venue": str(meta.loc[key, "venue"]) if key in meta.index and pd.notna(meta.loc[key, "venue"]) else "",
                    "host": host, "editions": eds, "verdict": verdict,
                    "host_effect_pct": float(pct(hg["excess"].mean())) if len(hg) else None,
                    "host_p": [float(x) for x in hg.sort_values("window")["p_value"]] if len(hg) else [],
                    "host_hits": host_hits,
                    "footprint": {b: round(float(pct(r.excess)), 0) for b, r in fp.sort_values("excess", ascending=False).iterrows()},
                    "tentative": {b: round(float(pct(r.excess)), 0) for b, r in tent.sort_values("excess", ascending=False).iterrows()},
                    "effect": {b: round(float(pct(r.excess)), 0) for b, r in per.iterrows() if np.isfinite(r.excess)},
                    "hits": {b: [int(r.hits), int(r.n)] for b, r in per.iterrows()},
                    "chance_footprint": round(len(rated & set(per.index)) * hp ** len(eds), 2) if multi else None,
                    "benchmark": g["benchmark"].iloc[0]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the no_regional sensitivity run")
    args = ap.parse_args()
    t0 = time.time()
    raw = (ROOT / "event_config.json").read_bytes()
    cfg, cfg_hash, clean = json.loads(raw), hashlib.sha256(raw).hexdigest(), committed_unchanged(ROOT / "event_config.json")
    base = PR.load_config(ROOT / "periods_config.json")
    paths = dict(base["paths"])
    syn = args.mode == "synthetic"
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(base["calendar"])
    geo = EV.load_geometry(ROOT / "data" / "public" / "barris.geojson")
    reg = EV.load_register(ROOT / "data" / "public" / "event_register.csv")
    out = ROOT / "outputs" / args.mode / "events_product"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    if syn:
        import make_synthetic_events as ME
        paths.update({k: v for k, v in ME.write_synthetic_events(out / "_inputs", pop, cal, geo, reg).items() if k != "planted"})
    miss = [f"{k}: {paths[k]}" for k in ("tourism_zip", "codemap") if not Path(paths[k]).exists()]
    if miss:
        log("Missing input files:\n  " + "\n  ".join(miss)); sys.exit(1)
    log(f"Event footprints · mode={args.mode} · config {cfg_hash[:12]}")
    cmap = C.load_codemap(paths["codemap"])
    tb_all, tc_all = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    eligible = sorted(latest[latest >= sp.DEFAULT_MIN_POP].index)
    flagged = set()
    fj = ROOT / "outputs" / args.mode / "forecast" / "forecast.json"
    if fj.exists():
        flagged = set((json.loads(fj.read_text(encoding="utf-8")).get("live") or {}).get("quality_flagged") or [])
    rated = set(eligible) - flagged
    inst = trim_holidays(EV.event_instances(cal, reg, geo), cal)

    def run(vis):
        b, c = PR.daily_panel(PR.filter_visitors(tb_all, vis), PR.filter_visitors(tc_all, vis), pop)
        cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
        return analyse_all(b, c, cat, inst, geo, eligible, base, cfg)

    U, st = run(cfg["visitors"])
    log(f"    {U['window'].nunique() if len(U) else 0} editions analysed in {time.time() - t0:.0f} s")
    E = footprints(U, inst, rated, cfg)
    sens = {}
    if not args.no_sensitivity:
        U2, _ = run(cfg["visitors_sensitivity"])
        E2 = footprints(U2, inst, rated, cfg) if len(U2) else {}
        sens = {k: {"host_effect_pct": v["host_effect_pct"], "verdict": v["verdict"]} for k, v in E2.items()}

    # tables
    U.assign(name=U["barri"].map(names), effect_pct=pct(U["rel_uplift"]), excess_pct=pct(U["excess"])) \
        .drop(columns=["rel_uplift", "excess"]).round(4).to_csv(out / "tables" / "event_barri_effects.csv", index=False)
    st.to_csv(out / "tables" / "event_editions_status.csv", index=False)

    # sheet
    L = [f"# Event footprints: caused by the event ({args.mode} data)", ""]
    if syn:
        L += ["> **SYNTHETIC DATA with planted effects (Primavera, Festa de Gràcia, MWC); Sónar is the negative control. "
              "Nothing here is a finding.**", ""]
    L += [f"Rules: `event_config.json` fixed on {cfg['fixed_on']} (sha256 {cfg_hash[:12]}"
          + ("" if clean is None else ", unchanged since the last commit" if clean else ", **not committed or MODIFIED**") + "). "
          f"Visitors = {cfg['visitors']}. Effect = % more visitors per resident on the event days than on comparable ordinary "
          f"days of the same season, beyond {cfg['benchmark']} barris (> 5 km from the venue; the city for events without venue), "
          f"minus the median of {cfg['n_placebo']} placebo pseudo-events. Footprint = p <= {cfg['hit_p']} in every edition (>= 2) and "
          f"at least +{cfg['min_effect_pct']}%. Public holidays at either end of an event are trimmed off its window.", "",
          "## Host barri: does the event move it?", ""]
    rows = [{"event": v["name"], "editions": len(v["editions"]), "host": names.get(v["host"], v["host"]) or "–",
             "host effect": f"{v['host_effect_pct']:+.0f}%" if v["host_effect_pct"] is not None else "–",
             "host p by edition": ", ".join(f"{p:.2f}" for p in v["host_p"]) or "–", "verdict": v["verdict"],
             f"{cfg['visitors_sensitivity']}": (f"{sens[k]['host_effect_pct']:+.0f}% ({sens[k]['verdict']})"
                                               if k in sens and sens[k]["host_effect_pct"] is not None else "–"),
             "footprint barris": len(v["footprint"]), "by chance": v["chance_footprint"] if v["chance_footprint"] is not None else "–"}
            for k, v in sorted(E.items(), key=lambda kv: -(kv[1]["host_effect_pct"] or -1e9))]
    L += [X.md_table(pd.DataFrame(rows)), "",
          f"Smallest attainable p with {cfg['n_placebo']} placebos = {1 / (1 + cfg['n_placebo']):.3f}. 'by chance' = barris "
          "expected to pass the footprint rule with no real effect.", "", "## Footprints", ""]
    for k, v in sorted(E.items(), key=lambda kv: -len(kv[1]["footprint"])):
        if v["footprint"] or v["tentative"]:
            fp = v["footprint"] or v["tentative"]
            L += [f"- **{v['name']}**{' (tentative: one edition)' if not v['footprint'] else ''}: "
                  + ", ".join(f"{names.get(b, b)} {x:+.0f}%" for b, x in list(fp.items())[:12])]
    L += ["", "Log ratios, percentages and p-values only; no visitor counts. Derived from confidential data: share only as "
          "agreed (risk R10).", ""]
    (out / "EVENTS_SHEET.md").write_text("\n".join(L), encoding="utf-8")
    (out / "events.json").write_text(json.dumps(X.to_jsonable({
        "mode": args.mode, "config_sha256": cfg_hash, "config_unchanged": clean, "hit_p": cfg["hit_p"],
        "n_placebo": cfg["n_placebo"], "visitors": cfg["visitors"], "events": E, "sensitivity": sens,
        "runtime_s": round(time.time() - t0, 1)}), indent=2), encoding="utf-8")
    shown = [v["name"] for v in E.values() if v["verdict"] == "caused"]
    log(f"Host effect shown for {len(shown)} of {sum(v['verdict'] != 'no venue' for v in E.values())} events with a venue: "
        + ", ".join(shown))
    log(f"Done in {time.time() - t0:.0f} s. Read {out / 'EVENTS_SHEET.md'}")
    if not syn:
        log("Derived from confidential Telefonica data: share it only as agreed (risk R10).")


if __name__ == "__main__":
    main()
