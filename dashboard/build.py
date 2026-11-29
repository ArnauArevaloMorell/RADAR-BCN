"""RADAR-BCN | Build the dashboard: one self-contained HTML file (works offline) from forecast/run_v1.py outputs.

    python -m dashboard.build                    # real outputs -> outputs/real/dashboard/RADAR-BCN.html (local only, R10)
    python -m dashboard.build --mode synthetic   # FAKE outputs, for checking the page

Run forecast/run_v1.py first. The page holds percentages, percentiles, levels and ranks only (no visitor counts), but it
is derived from confidential data: it stays in outputs/real/ and is shared only as agreed.
The page itself (HTML, CSS, JavaScript) is dashboard/template.html; this script only fills in the data.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from shared import periods as PR
from shared import barris as sp

ROOT = Path(__file__).resolve().parents[1]
LVL = {"not rated": -1, "normal": 0, "watch": 1, "prepare": 2, "act": 3}


def simplified_geometry(path: Path, tol: float = 0.00004) -> dict:
    import geopandas as gpd
    g = gpd.read_file(path)
    g["code"] = g["BARRI"].astype(str).str.zfill(2)
    g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    feats = []
    for _, r in g.iterrows():
        polys = [r.geometry] if r.geometry.geom_type == "Polygon" else list(r.geometry.geoms)
        feats.append({"code": r["code"], "rings": [[[round(x, 5), round(y, 5)] for x, y in p.exterior.coords] for p in polys]})
    return {"features": feats}


def _need(paths, mode):
    miss = [str(p) for p in paths if not p.exists()]
    if miss:
        raise SystemExit("Run `python -m forecast.run_v1" + (" --mode synthetic" if mode == "synthetic" else "") +
                         "` first. Missing:\n  " + "\n  ".join(miss))


def _r(v, n=1):
    return None if pd.isna(v) else round(float(v), n)


def _levels(a: pd.DataFrame) -> dict:
    d = {"lv": {b: LVL[v] for b, v in a["level"].items()},
         "us": {b: LVL[v] for b, v in a["usual_suspects_level"].items()},
         "pk": {b: _r(v * 100, 0) for b, v in a["peak_pct"].items()},
         "su": {b: _r(v * 100, 0) for b, v in a["surge_pct"].items()},
         "rv": {b: _r(v) for b, v in a["rise_vs_city_pp"].items()},
         "ov": {b: _r(v, 0) for b, v in a["vs_average_pct"].items()} if "vs_average_pct" in a else {},
         "ctx": {b: v for b, v in a["context"].items()}}
    if "actual_level" in a:
        d["al"] = {b: LVL[v] for b, v in a["actual_level"].items()}
        d["ar"] = {b: _r(v) for b, v in a["actual_rise_vs_city_pp"].items()}
        if "actual_vs_average_pct" in a:
            d["oa"] = {b: _r(v, 0) for b, v in a["actual_vs_average_pct"].items()}
    return d


def insights(summ: pd.DataFrame, alb: pd.DataFrame, fj: dict, cfg: dict, all_live: pd.DataFrame, obs: pd.DataFrame, L0: int,
             pred: pd.DataFrame | None = None, live_fc: pd.DataFrame | None = None) -> dict:
    """The figures behind the overview page, computed from the run's tables (nothing is hard-coded).
    'own' = % above the barri's own normal (its ordinary days before the window), the number a manager reads first."""
    own = {}
    if "actual_vs_average_pct" in alb:
        al0 = alb[alb["lead"] == L0]
        own = {(t, b): v for t, b, v in zip(al0["target"], al0["barri"], al0["actual_vs_average_pct"])}
    lead = cfg["primary_lead_days"]
    s = summ[summ["lead"] == lead].set_index("model")
    acc = {"lead": lead, "rho": _r(s.loc["RADAR", "spearman"], 2), "topk": _r(s.loc["RADAR", "top_k_precision"], 2),
           "ly_topk": _r(s.loc["B2 own last year", "top_k_precision"], 2), "chance": _r(s.loc["RADAR", "chance"], 2),
           "windows": int(s.loc["RADAR", "windows"])} if "RADAR" in s.index else {}
    live = fj.get("live") or {}
    horizon = {"radar": live.get("accuracy_by_lead") or {}, "last_year": live.get("accuracy_by_lead_last_year") or {}}
    b0 = alb[alb["lead"] == L0]
    ev = b0[(b0["context"] == "event_host") & b0["actual_rise_vs_city_pp"].notna()].copy()
    ev["key"] = ev["target"].str.rsplit("_", n=1).str[0]
    ev = ev.sort_values("actual_rise_vs_city_pp", ascending=False).drop_duplicates("key")
    foot = [{"t": r.target, "b": r.barri, "ar": _r(r.actual_rise_vs_city_pp, 0), "rv": _r(r.rise_vs_city_pp, 0),
             "own": _r(own.get((r.target, r.barri)), 0), "lv": LVL[r.level], "al": LVL[r.actual_level]} for r in ev.head(4).itertuples()]
    av = (fj.get("alerts") or {}).get("validation") or {}
    sm, nw = av.get("summary") or {}, av.get("n_windows") or 0
    new = {"n_windows": nw, "per_window": round(sm["RADAR"]["new_hotspots"] / nw, 1) if nw and "RADAR" in sm else None,
           "recall": {m: round(d["new_recall"], 2) for m, d in sm.items()},
           "precision": {m: round(d["precision"], 2) for m, d in sm.items()},
           "per_window_alerts": {m: round(d["alerts_per_window"], 1) for m, d in sm.items()}}
    xm = b0[b0["target"].str.startswith("christmas")]
    xmas = {}
    if len(xm):
        t = sorted(xm["target"].unique())[-1]
        g = xm[(xm["target"] == t) & (xm["actual_level"] != "not rated") & ~xm["usual_suspects_level"].isin(["prepare", "act"])]
        g = g.sort_values("actual_vs_average_pct" if "actual_vs_average_pct" in g else "actual_rise_vs_city_pp", ascending=False).head(4)
        xmas = {"t": t, "top": [{"b": r.barri, "ar": _r(r.actual_rise_vs_city_pp, 0), "own": _r(own.get((t, r.barri)), 0),
                                 "lv": LVL[r.level]} for r in g.itertuples()]}
    rec = [{"b": b, "share": round(r.k / r.n, 2)} for b, r in obs.head(6).iterrows()]
    sealed = []
    if len(all_live):
        for t, g in all_live.groupby("target", sort=False):
            if g["confidence"].iloc[0] in ("high", "medium"):
                act = g[g["level"] == "act"].sort_values("peak_pct", ascending=False)["barri"].tolist()
                prep = g[g["level"] == "prepare"].sort_values("peak_pct", ascending=False)["barri"].tolist()
                sealed.append({"t": t, "conf": g["confidence"].iloc[0], "act": act[:5], "prepare": prep[:5],
                               "start": str(g["start"].iloc[0]), "end": str(g["end"].iloc[0])})
    # spotlight: the next sealed window with high or medium confidence, its barris most above their own normal
    spot = []
    if live_fc is not None and len(live_fc) and len(all_live):
        lvl = all_live.set_index(["target", "barri"])["level"]
        confs = (fj.get("live") or {}).get("confidence", {})
        order = [t for t in live_fc["target"].drop_duplicates() if confs.get(t) in ("high", "medium")]
        order = (order or list(live_fc["target"].drop_duplicates()[:1]))[:2]
        for t in order:
            g = live_fc[live_fc["target"] == t]
            al = all_live[(all_live["target"] == t) & (all_live["level"] != "not rated")]
            col = "vs_average_pct" if "vs_average_pct" in al else "rise_vs_city_pp"
            r = al.sort_values(col, ascending=False)
            spot.append({"t": t, "conf": confs.get(t, ""), "lead": int(g["lead"].iloc[0]),
                         "top": [{"b": bb, "own": _r(v, 0), "lv": LVL.get(lvl.get((t, bb), "normal"), 0)}
                                 for bb, v in zip(r["barri"].head(5), r[col].head(5))],
                         "n_above_20": int((r[col] >= 20).sum()), "n_rated": int(len(r))})
    p = fj.get("paired_vs_b2") or {}
    limits = {"success": fj.get("success"), "diff": _r(p.get("mean_diff"), 3), "ci": p.get("ci90"),
              "quality": len(live.get("quality_flagged") or []), "horizon_days": 112}
    return {"acc": acc, "horizon": horizon, "footprints": foot, "new": new, "xmas": xmas, "recurring": rec,
            "sealed": sealed, "limits": limits, "spot": spot}


def event_footprints(alb: pd.DataFrame, L0: int) -> dict:
    """Per recurring event: what happened in each barri vs its average day, averaged over the past editions."""
    if "actual_vs_average_pct" not in alb:
        return {}
    b = alb[(alb["lead"] == L0) & (alb["kind"] == "event") & (alb["actual_level"] != "not rated")].copy()
    b["key"] = b["target"].str.rsplit("_", n=1).str[0]
    out = {}
    for key, g in b.groupby("key"):
        m = g.groupby("barri").agg(oa=("actual_vs_average_pct", "mean"), ar=("actual_rise_vs_city_pp", "mean"),
                                   host=("context", lambda x: bool((x == "event_host").any())),
                                   alert=("actual_level", lambda x: float(x.isin(["prepare", "act"]).mean())))
        m = m.dropna(subset=["oa"])
        if m.empty:
            continue
        out[key] = {"editions": sorted(g["target"].unique()), "oa": {k: _r(v, 0) for k, v in m["oa"].items()},
                    "ar": {k: _r(v, 0) for k, v in m["ar"].items()}, "alert": {k: round(v, 2) for k, v in m["alert"].items()},
                    "host": sorted(m.index[m["host"]].tolist()), "city": _r(m["oa"].median(), 0)}
    return out


def fingerprints(alb: pd.DataFrame, L0: int) -> dict:
    """Per barri: the windows in which it rises most and least vs its average day (what happened, 2024-2025)."""
    if "actual_vs_average_pct" not in alb:
        return {}
    b = alb[(alb["lead"] == L0) & (alb["actual_level"] != "not rated")].copy()
    b["key"] = b["target"].str.rsplit("_", n=1).str[0]
    m = b.groupby(["barri", "key"])["actual_vs_average_pct"].mean().dropna()
    out = {}
    for barri, g in m.groupby(level=0):
        g = g.droplevel(0).sort_values(ascending=False)
        out[barri] = {"peaks": [[k, _r(v, 0)] for k, v in g.head(3).items() if v >= 10],
                      "calm": [[k, _r(v, 0)] for k, v in g.tail(2).items() if v <= -10][::-1],
                      "alert_share": round(float(b[b["barri"] == barri]["actual_level"].isin(["prepare", "act"]).mean()), 2)}
    return out


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def build(mode: str, model: str = "auto") -> Path:
    """model: 'v3' / 'v2' = the product files of forecast/run_v3.py / forecast/run_v2.py, 'v1' = forecast/run_v1.py.
    'auto' = v3 if its pre-registered dashboard rule says it is better (v3.json better_than_v2), else v2 if present,
    else v1."""
    v2_base = ROOT / "outputs" / mode / "forecast_v2" / "product"
    v3_base = ROOT / "outputs" / mode / "forecast_v3" / "product"
    v3j = load_json(ROOT / "outputs" / mode / "forecast_v3" / "v3.json") or {}
    if model == "auto":
        model = "v3" if (v3_base / "forecast.json").exists() and v3j.get("better_than_v2") else \
            "v2" if (v2_base / "forecast.json").exists() else "v1"
    base = {"v3": v3_base, "v2": v2_base}.get(model, ROOT / "outputs" / mode / "forecast")
    tab, live_dir = base / "tables", base / "live"
    files = {k: tab / f"{k}.csv" for k in ("predictions_uplift_pct", "scores_by_window", "summary_by_lead", "alerts_backtest")}
    _need(list(files.values()) + [base / "forecast.json"], mode)
    pred = pd.read_csv(files["predictions_uplift_pct"], dtype={"barri": str})
    sc = pd.read_csv(files["scores_by_window"])
    summ = pd.read_csv(files["summary_by_lead"])
    alb = pd.read_csv(files["alerts_backtest"], dtype={"barri": str})
    fj = json.loads((base / "forecast.json").read_text(encoding="utf-8"))
    lf_path, la_path = live_dir / "live_forecasts.csv", live_dir / "alerts_live.csv"
    live = pd.read_csv(lf_path, dtype={"barri": str}) if lf_path.exists() else pd.DataFrame()
    all_live = pd.read_csv(la_path, dtype={"barri": str}) if la_path.exists() else pd.DataFrame()
    cfg = json.loads((ROOT / "config" / "forecast_config.json").read_text(encoding="utf-8"))
    acfg = json.loads((ROOT / "config" / "action_config.json").read_text(encoding="utf-8"))
    pcfg = PR.load_config(ROOT / "config" / "periods_config.json")
    pop = sp.load_population(ROOT / pcfg["paths"]["population"])
    latest = pop[pop["year"] == pop["year"].max()]
    names = latest.set_index("neighbourhood_code")["neighbourhood_name"].to_dict()
    eligible = sorted(latest.loc[latest["resident_population"] >= PR.MIN_POP, "neighbourhood_code"])
    quality = (fj.get("live") or {}).get("quality_flagged", [])
    cal = PR.load_calendar(ROOT / pcfg["calendar"])
    w = PR.windows(cal)
    w["target"] = w["key"] + "_" + w["year"].astype(str)
    meta = w.drop_duplicates("target").set_index("target")[["start", "end", "name", "key"]]
    label = lambda t: str(meta.loc[t, "name"]) if t in meta.index else t
    key_of = lambda t: str(meta.loc[t, "key"]) if t in meta.index else t.rsplit("_", 1)[0]

    windows = []
    if len(live):
        conf = (fj.get("live") or {}).get("confidence", {})
        al = all_live.set_index(["target", "barri"]) if len(all_live) else None
        for t, g in live.groupby("target", sort=False):
            ld = {"f": {b: _r(v) for b, v in zip(g["barri"], g["forecast_pct"])},
                  "s": {b: _r(v) for b, v in zip(g["barri"], g["seasonal_naive_pct"])}}
            if al is not None and t in al.index.get_level_values(0):
                ld.update(_levels(al.loc[t]))
            windows.append({"id": f"s:{t}", "target": t, "group": "sealed", "label": label(t), "key": key_of(t),
                            "kind": g["kind"].iloc[0], "start": str(g["start"].iloc[0]), "end": str(g["end"].iloc[0]),
                            "conf": conf.get(t, ""), "host": sorted(g.loc[g["host"] == 1, "barri"]),
                            "leads": {str(int(g["lead"].iloc[0])): ld}})
    ab = alb.set_index(["target", "lead", "barri"]).sort_index()
    for t, g in pred.sort_values("year").groupby("target", sort=False):
        leads = {}
        for L, gl in g.groupby("lead"):
            s = sc[(sc["target"] == t) & (sc["lead"] == L)].set_index("model")
            ld = {"f": dict(zip(gl["barri"], gl["RADAR_pct"].round(1))), "s": dict(zip(gl["barri"], gl["B2 own last year_pct"].round(1))),
                  "a": {b: _r(v) for b, v in zip(gl["barri"], gl["actual_pct"])},
                  "score": {m: {"rho": _r(s.loc[m, "spearman"], 3), "topk": _r(s.loc[m, "top_k_precision"], 2)}
                            for m in ("RADAR", "B2 own last year") if m in s.index}}
            try:
                ld.update(_levels(ab.loc[(t, L)]))
            except KeyError:
                pass
            leads[str(int(L))] = ld
        st = meta.loc[t] if t in meta.index else None
        windows.append({"id": f"b:{t}", "target": t, "group": "backtest", "label": label(t), "key": key_of(t),
                        "kind": g["kind"].iloc[0], "start": f"{st['start']:%Y-%m-%d}" if st is not None else "",
                        "end": f"{st['end']:%Y-%m-%d}" if st is not None else "",
                        "host": sorted(g.loc[g["host"] == 1, "barri"].unique()), "leads": leads})
    windows.sort(key=lambda x: (x["start"], x["target"]))

    evidence = [{"lead": int(r.lead), "model": r.model, "windows": int(r.windows), "rho": round(float(r.spearman), 3),
                 "topk": None if pd.isna(r.top_k_precision) else round(float(r.top_k_precision), 2), "chance": round(float(r.chance), 2)}
                for r in summ.itertuples() if r.model in ("RADAR", "B2 own last year")]
    av = (fj.get("alerts") or {}).get("validation") or {}
    L0 = av.get("lead", cfg["primary_lead_days"])
    b0 = alb[alb["lead"] == L0]
    alert = ["prepare", "act"]
    caught = b0[b0["level"].isin(alert) & b0["actual_level"].isin(alert) & ~b0["usual_suspects_level"].isin(alert)]
    obs = b0[b0["actual_level"] != "not rated"].assign(alert=lambda d: d["actual_level"].isin(alert)) \
        .groupby("barri").agg(n=("target", "nunique"), k=("alert", "sum"))
    obs = obs[obs["k"] / obs["n"] >= 0.5].sort_values("k", ascending=False)
    ins = insights(summ, alb, fj, cfg, all_live, obs, L0, pred, live)
    v2_path = ROOT / "outputs" / mode / "forecast_v2" / "v2.json"
    v2 = {}
    if model == "v3" and v3j.get("coverage"):
        cv = v3j["coverage"]
        ren = lambda d: {("RADAR v2" if k == "RADAR v3" else "RADAR v2 (previous)" if k == "RADAR v2" else k): v for k, v in (d or {}).items()}
        sc3 = v3j.get("spearman_critical") or {}
        v2 = {"k": cv.get("k"), "lead": cv.get("lead"), "windows": cv.get("windows"), "rated": cv.get("rated"),
              "mean": ren(cv.get("mean")), "hot": ren(cv.get("hotspots")), "better": None,
              "cmp": {k.replace("RADAR v3", "RADAR v2"): {"d": v.get("mean_diff"), "ci": v.get("ci90"), "w": v.get("wins"), "l": v.get("losses")}
                      for k, v in (cv.get("compare") or {}).items() if v.get("n")},
              "success": v3j.get("success"), "rho": {"RADAR v2": sc3.get("RADAR v3"), "B2 own last year": sc3.get("B2 own last year")},
              "label": "v3", "cfg": "config/forecast_v3_config.json"}
    elif v2_path.exists():
        vj = json.loads(v2_path.read_text(encoding="utf-8"))
        cv = vj.get("coverage") or {}
        v2 = {"k": cv.get("k"), "lead": cv.get("lead"), "windows": cv.get("windows"), "rated": cv.get("rated"),
              "mean": cv.get("mean"), "hot": cv.get("hotspots"), "better": cv.get("primary_better"),
              "cmp": {k: {"d": v.get("mean_diff"), "ci": v.get("ci90"), "w": v.get("wins"), "l": v.get("losses")}
                      for k, v in (cv.get("compare") or {}).items() if v.get("n")},
              "curve": cv.get("curve"), "success": vj.get("success_v2"), "rho": vj.get("spearman"),
              "vs_b2": {"d": (vj.get("paired_v2_b2") or {}).get("mean_diff"), "ci": (vj.get("paired_v2_b2") or {}).get("ci90")}}
    ev_path = ROOT / "outputs" / mode / "events_product" / "events.json"
    causal = {}
    if ev_path.exists():
        ej = json.loads(ev_path.read_text(encoding="utf-8"))
        causal = {k: {"v": e["verdict"], "h": e["host"], "hp": _r(e["host_effect_pct"], 0) if e["host_effect_pct"] is not None else None,
                      "p": [round(x, 2) for x in e["host_p"]], "fp": e["footprint"], "tn": e["tentative"], "ef": e["effect"],
                      "hit": e["hits"], "ed": e["editions"], "ch": e["chance_footprint"],
                      "s2": {"v": e["second"]["verdict"], "hp": _r(e["second"]["host_effect_pct"], 0) if e["second"]["host_effect_pct"] is not None else None,
                             "fp": e["second"]["footprint"], "ef": e["second"]["effect"]} if e.get("second") else None,
                      "lc": {"v": e["local"]["verdict"], "hp": _r(e["local"]["host_effect_pct"], 0) if e["local"]["host_effect_pct"] is not None else None,
                             "fi": e["local"]["fills"], "em": e["local"]["empties"], "ef": e["local"].get("effect", {}),
                             "fo": e["local"].get("focus", []), "fl": e["local"].get("focus_label", "")} if e.get("local") else None}
                  for k, e in ej["events"].items()}
        causal = {"ev": causal, "hit_p": ej["hit_p"], "n_placebo": ej["n_placebo"]}
    pj = load_json(ROOT / "outputs" / mode / "people" / "people.json") or {}
    people = {"ev": {g: {k: {"v": e["verdict"], "hp": _r(e["host_effect_pct"], 0) if e["host_effect_pct"] is not None else None,
                             "fp": e.get("fills", e.get("footprint", {})), "em": e.get("empties", {}), "ef": e.get("effect", {}),
                             "fo": e.get("focus", []), "fl": e.get("focus_label", "")} for k, e in v.items()}
                     for g, v in (pj.get("events") or {}).items()},
              "trends": {b: {("outside" if g == "visitors" else g): v for g, v in r.items()} for b, r in (pj.get("trends") or {}).items()},
              "disp": [{"barri": r["barri"], "t": r["tourists_pct"], "r": r["residents_pct"]} for r in pj.get("displacement") or []],
              "co": {k: v for k, v in (pj.get("crowding_out") or {}).items() if k != "per_window"},
              "drivers": {k: {("outside" if g == "visitors" else g): v for g, v in r.items()} for k, r in (pj.get("drivers") or {}).items()},
              "busy": {k: {("outside" if g == "visitors" else g): v for g, v in r.items()} for k, r in (pj.get("busy") or {}).items()}} if pj else {}
    routes = {}
    for f in sorted((ROOT / "data" / "public" / "routes").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        gpx = f.with_suffix(".gpx")
        if gpx.exists():                                   # an official track replaces the approximate line
            pts = re.findall(r'<trkpt[^>]*lat="([-0-9.]+)"[^>]*lon="([-0-9.]+)"', gpx.read_text(encoding="utf-8", errors="ignore"))
            if pts:
                r = dict(r, approximate=False, source=f"Official track ({gpx.name})", points=[[float(lo), float(la)] for la, lo in pts[::5]])
        routes[f.stem] = {"pts": [[round(x, 5), round(y, 5)] for x, y in r["points"]], "approx": bool(r.get("approximate")), "src": r.get("source", "")}
    imp_path = ROOT / "outputs" / mode / "impact" / "impact.json"
    impact = {}
    if imp_path.exists():
        ij = json.loads(imp_path.read_text(encoding="utf-8"))
        r = (ij.get("results") or {}).get("tourism_sensitive") or {}
        impact = {"q1": ij.get("q1_success"), "rho": r.get("mean_spearman"), "ci": r.get("ci90"), "windows": r.get("windows"),
                  "plus10": (r.get("elasticity") or {}).get("plus10_pct")}
    payload = {
        "ins": ins, "mode": mode, "model": model, "names": names, "eligible": eligible, "quality": quality, "topk": cfg["top_k"], "windows": windows,
        "evidence": evidence, "vlead": L0,
        "verdict": {"success": fj.get("success"), "radar": fj.get("radar_spearman"), "b2": fj.get("b2_spearman"),
                    "paired": fj.get("paired_vs_b2"), "lead": cfg["primary_lead_days"], "definition": cfg["visitors_primary"]},
        "seal": {"sha256": (fj.get("live") or {}).get("sha256"), "data_end": (fj.get("live") or {}).get("data_end")},
        "alerts": {"validation": av, "rated": (fj.get("alerts") or {}).get("rated"),
                   "caught": [{"t": r.target, "b": r.barri, "lv": LVL[r.level], "al": LVL[r.actual_level],
                               "rv": _r(r.rise_vs_city_pp), "ar": _r(r.actual_rise_vs_city_pp)} for r in caught.itertuples()],
                   "recurring": [{"b": b, "n": int(r.n), "k": int(r.k)} for b, r in obs.iterrows()]},
        "events": event_footprints(alb, L0), "finger": fingerprints(alb, L0), "impact": impact, "v2": v2, "causal": causal, "people": people, "routes": routes,
        "measures": acfg["measures"], "geo": simplified_geometry(ROOT / "data" / "public" / "barris.geojson")}
    out = ROOT / "outputs" / mode / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "RADAR-BCN.html"
    tpl = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    f.write_text(tpl.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")),
                 encoding="utf-8")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--model", choices=("auto", "v1", "v2", "v3"), default="auto",
                    help="auto: v3 if its pre-registered rule says it beats v2, else v2 if run, else v1")
    a = ap.parse_args()
    f = build(a.mode, a.model)
    m = re.search(r'"model":"(v\d)"', f.read_text(encoding="utf-8"))
    print(f"Dashboard: {f}  (forecast model {m.group(1) if m else '?'}; open it in a browser)")


if __name__ == "__main__":
    main()
