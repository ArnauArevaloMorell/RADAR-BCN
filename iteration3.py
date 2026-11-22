"""RADAR-BCN | Iteration 3 (WBS 1.4.1 - 1.4.10) as one library: decisions, runs, sensitivity, ranking, profile sheets.

`run_iteration3.py` is the command-line entry point; this module holds the pieces so they can be tested.

Order of work, and why it is enforced:
  1. data quality of the integrated dataset
  2. weight check inside 2023-2024 (Follow-up Register R2) - never reads 2025
  3. GATE: the team decisions in iteration3_config.json (hit rule, saturated set, visitor segments, weights) must be
     confirmed BEFORE the 2025 result is computed; the run records them in a lock file and flags any later change
  4. 2025 validation against the baseline (1.4.7) + sensitivity (hit rule, segments, saturated set, missing days I17)
  5. risk ranking (1.4.8), risk levels and map, clusters (1.4.9), profile sheets (1.4.10)
  6. a results bundle with aggregated outputs only (no trip or visitor counts) for the Iteration 3 report
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import textwrap
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import clusters as CL
import codes as C
import eti as E
import indicators as I
import outlook as O
import pipeline as P
import riskmap as RM
import spillover as sp
import telefonica_io as T
import tourism as TM
import validation as V

VERSION = "0.1"
DECISION_KEYS = ("hit_rule", "k", "segments", "saturated", "weights", "risk_cuts")
DISTRICTS = {1: "Ciutat Vella", 2: "Eixample", 3: "Sants-Montjuïc", 4: "Les Corts", 5: "Sarrià-Sant Gervasi",
             6: "Gràcia", 7: "Horta-Guinardó", 8: "Nou Barris", 9: "Sant Andreu", 10: "Sant Martí"}
SAT_METHODS = ("top_k_pressure", "top_k_pressure_floor", "list")
ALL_SEGMENTS = ("Internacional", "Nacional", "Regional", "Residente")

# chart style shared with notebooks 04-06 (one accent hue + neutral grey, hairline grid)
SURFACE, BLUE, GRAY = "#fcfcfb", "#2a78d6", "#898781"
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
LIGHT_BLUE = "#9ec5f4"


# =========================================================================== config and decisions
DEFAULTS = {
    "decisions_confirmed": False, "decided_on": "", "decided_with": "",
    "hit_rule": "top_quartile", "k": 10, "segments": ["Internacional", "Nacional", "Regional"],
    "saturated": {"method": "top_k_pressure", "k": 10, "min_mean_visitors": None, "list": []},
    "weights": dict(E.DEFAULT_WEIGHTS), "risk_cuts": list(RM.CUTS),
    "profile_sheets": {"which": "at_risk", "max": 25},
    "paths": {"population": "data/public/Padro_population_by_neighbourhood_2023_2025.csv",
              "mobility_monthly": "data/telefonica/mobility_monthly_od.csv",
              "codemap": "data/telefonica/mobility_monthly_od_codemap.csv",
              "coverage": "data/telefonica/mobility_monthly_od_coverage.csv",
              "tourism_zip": "data/telefonica/output_limite_legal_turismo_v2.zip",
              "geometry": "data/public/barris.geojson"},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k.startswith("_"):
            continue
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def validate_config(cfg: dict) -> dict:
    """Fail early, with a message a teammate can act on, if a decision is not one the code knows."""
    errs = []
    if cfg["hit_rule"] not in V.HIT_RULES:
        errs.append(f"hit_rule must be one of {V.HIT_RULES}, got {cfg['hit_rule']!r}")
    if not isinstance(cfg["k"], int) or not 3 <= cfg["k"] <= 30:
        errs.append(f"k must be an integer between 3 and 30, got {cfg['k']!r}")
    bad = set(cfg["segments"]) - set(ALL_SEGMENTS)
    if bad or not cfg["segments"]:
        errs.append(f"segments must be a non-empty subset of {ALL_SEGMENTS}, got {cfg['segments']}")
    s = cfg["saturated"]
    if s["method"] not in SAT_METHODS:
        errs.append(f"saturated.method must be one of {SAT_METHODS}, got {s['method']!r}")
    if s["method"] == "top_k_pressure_floor" and not s.get("min_mean_visitors"):
        errs.append("saturated.method = top_k_pressure_floor needs saturated.min_mean_visitors (a number)")
    if s["method"] == "list":
        codes = [str(c).zfill(2) for c in s.get("list") or []]
        if not codes or any(c not in C.OFFICIAL_CODES for c in codes):
            errs.append(f"saturated.list must hold official barri codes '01'..'73', got {s.get('list')}")
    w = cfg["weights"]
    if set(w) != set(E.COMPONENTS) or any(float(v) < 0 for v in w.values()) or sum(float(v) for v in w.values()) <= 0:
        errs.append(f"weights must give a non-negative number to each of {E.COMPONENTS}, got {w}")
    cuts = cfg["risk_cuts"]
    if len(cuts) != 3 or cuts[0] <= 0 or not all(a < b for a, b in zip(cuts[:-1], cuts[1:])) or cuts[-1] >= 1:
        errs.append(f"risk_cuts must be three increasing cumulative shares below 1, got {cuts}")
    if cfg["profile_sheets"]["which"] not in ("at_risk", "at_risk_and_saturated", "all"):
        errs.append("profile_sheets.which must be at_risk, at_risk_and_saturated or all")
    if errs:
        raise ValueError("iteration3_config.json:\n  - " + "\n  - ".join(errs))
    cfg["weights"] = {k: float(v) for k, v in w.items()}
    if s["method"] == "list":
        s["list"] = [str(c).zfill(2) for c in s["list"]]
    return cfg


def load_config(path=None) -> dict:
    over = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    return validate_config(_merge(DEFAULTS, over))


def decisions(cfg: dict) -> dict:
    return {k: cfg[k] for k in DECISION_KEYS}


def decisions_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(decisions(cfg), sort_keys=True).encode()).hexdigest()[:16]


def check_lock(lock_path: Path, cfg: dict) -> dict:
    """Record the decisions used for the 2025 validation. A later run with different decisions is not refused (the
    team may have a reason) but it is flagged in every output, because changing them after seeing 2025 tunes on it."""
    now = datetime.now().isoformat(timespec="seconds")
    h = decisions_hash(cfg)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    else:
        lock = {"first_run": now, "first_hash": h, "first_decisions": decisions(cfg), "history": []}
    lock["history"].append({"run": now, "hash": h})
    lock["changed_after_first_run"] = h != lock["first_hash"]
    if lock["changed_after_first_run"]:
        lock["warning"] = ("The decisions differ from those of the first 2025 validation run "
                           f"({lock['first_run']}). Report the first result as the validation; "
                           "treat this one as a sensitivity run and record the change in the Follow-up Register.")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2, default=str), encoding="utf-8")
    return lock


def variants_for(weights: dict) -> dict:
    """The index being validated first (the team's fixed weights), then the reported-only variants."""
    equal = all(float(weights[c]) == 1.0 for c in E.COMPONENTS)
    first = {"ETI (equal weights)" if equal else "ETI (team weights)": weights}
    rest = {k: v for k, v in E.VARIANTS.items() if k != "ETI (equal weights)"}
    if not equal:
        rest = {"ETI (equal weights)": E.DEFAULT_WEIGHTS, **rest}
    return {**first, **rest}


# =========================================================================== inputs
@dataclass
class Inputs:
    mode: str
    pop: pd.DataFrame
    names: pd.Series
    tv: pd.DataFrame                      # T4 barri-month visitors (NaN = suppressed)
    tc: pd.DataFrame                      # T1 city-month visitors
    flows_for: Callable                   # segments -> monthly flows [month, origin, dest, trips]
    coverage: Optional[pd.DataFrame]      # ym, n_days, days_in_month (mobility days present per month)
    geometry_path: Optional[str]
    notes: list = field(default_factory=list)
    _cache: dict = field(default_factory=dict)

    def flows(self, segments) -> pd.DataFrame:
        key = tuple(sorted(segments))
        if key not in self._cache:
            self._cache[key] = self.flows_for(list(segments))
        return self._cache[key]

    @property
    def vp(self) -> pd.DataFrame:
        if "vp" not in self._cache:
            self._cache["vp"] = I.visitor_pressure_table(self.tv, self.pop)
        return self._cache["vp"]

    @property
    def cp(self) -> Optional[pd.DataFrame]:
        if "cp" not in self._cache:
            self._cache["cp"] = I.city_pressure_table(self.tc, self.pop) if self.tc is not None and len(self.tc) else None
        return self._cache["cp"]


SYNTHETIC_SEGMENT_SPLIT = {"Internacional": 0.30, "Nacional": 0.15, "Regional": 0.30, "Residente": 0.25}


def write_synthetic_inputs(dirpath, pop: pd.DataFrame) -> dict:
    """FAKE inputs in the exact layout the real run reads (aggregate_mobility.py output + the tourism zip), so the
    synthetic mode goes through the same loaders as the real one. February 2024 is written one day short (I17)."""
    import fixture as F
    from make_synthetic import make_synthetic_flows, make_synthetic_tourism
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    fm = sp.monthly_flows(sp.standardise_flows(make_synthetic_flows(pop)))
    rng = np.random.default_rng(3)
    parts = []
    for seg, share in SYNTHETIC_SEGMENT_SPLIT.items():
        noise = rng.lognormal(0, 0.05, len(fm))
        parts.append(fm.assign(segment=seg, viajes=np.round(fm["trips"] * share * noise).astype(int)))
    od = pd.concat(parts, ignore_index=True).drop(columns="trips").assign(n_rows=1, n_pos=lambda x: (x["viajes"] > 0).astype(int))
    od = od[["month", "segment", "origin", "dest", "viajes", "n_rows", "n_pos"]]
    od.to_csv(d / "mobility_monthly_od.csv", index=False)
    official = pop[["neighbourhood_code", "neighbourhood_name"]].drop_duplicates()
    pd.DataFrame({"code": [F.raw_code(int(c), digits=9) for c in official["neighbourhood_code"]],
                  "name": official["neighbourhood_name"].to_numpy(),
                  "official": official["neighbourhood_code"].to_numpy()}).to_csv(d / "mobility_monthly_od_codemap.csv", index=False)
    yms = pd.period_range("2023-01", "2025-08", freq="M")
    cov = pd.DataFrame({"ym": yms.astype(str), "days_in_month": yms.days_in_month})
    cov["n_days"] = cov["days_in_month"] - (cov["ym"] == "2024-02").astype(int)
    cov["complete"] = cov["n_days"] == cov["days_in_month"]
    cov.to_csv(d / "mobility_monthly_od_coverage.csv", index=False)
    t = make_synthetic_tourism(pop)
    F.write_tourism_zip(t["T4"], t["T1"], d / "turismo.zip")
    return {"mobility_monthly": str(d / "mobility_monthly_od.csv"), "codemap": str(d / "mobility_monthly_od_codemap.csv"),
            "coverage": str(d / "mobility_monthly_od_coverage.csv"), "tourism_zip": str(d / "turismo.zip")}


def missing_inputs(paths: dict) -> list:
    need = ("population", "mobility_monthly", "codemap", "tourism_zip")
    return [f"{k}: {paths[k]}" for k in need if not Path(paths[k]).exists()]


def load_inputs(cfg: dict, mode: str = "real", workdir=None) -> Inputs:
    paths = dict(cfg["paths"])
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    notes = []
    if mode == "synthetic":
        paths.update(write_synthetic_inputs(workdir or "outputs/synthetic/iteration3/_inputs", pop))
        notes.append("SYNTHETIC inputs: the generator plants the answer. Nothing here is a finding.")
    elif mode != "real":
        raise ValueError("mode must be 'real' or 'synthetic'")
    miss = missing_inputs(paths)
    if miss:
        raise FileNotFoundError("missing input files (see README, 'Iteration 3'):\n  " + "\n  ".join(miss))
    cmap = C.load_codemap(paths["codemap"])
    tv = TM.load_barrio_month(paths["tourism_zip"], cmap)
    tc = TM.load_city_month(paths["tourism_zip"])
    mob = paths["mobility_monthly"]
    cov = None
    if paths.get("coverage") and Path(paths["coverage"]).exists():
        cov = pd.read_csv(paths["coverage"], dtype={"ym": str})
        if "days_in_month" not in cov:
            cov["days_in_month"] = pd.PeriodIndex(cov["ym"], freq="M").days_in_month
    else:
        notes.append("mobility coverage file not found: the missing-days check (I17) is skipped")
    geo = paths.get("geometry") if paths.get("geometry") and Path(paths["geometry"]).exists() else None
    if geo is None:
        notes.append("barri boundaries not found: the risk map is drawn as a labelled schematic grid (not a map)")
    return Inputs(mode=mode, pop=pop, names=names, tv=tv, tc=tc,
                  flows_for=lambda segs: T.load_monthly_aggregate(mob, segments=segs),
                  coverage=cov, geometry_path=geo, notes=notes)


def data_quality(inp: Inputs, segments) -> dict:
    months = pd.DatetimeIndex(sorted(inp.tv["month"].unique()))
    seg = TM.segment_totals(inp.tv)
    fm = inp.flows(segments)
    q = {
        "t4_first_month": f"{months.min():%Y-%m}", "t4_last_month": f"{months.max():%Y-%m}", "t4_months": len(months),
        "t4_barris": int(inp.tv["barrio"].nunique()),
        "t4_segments_suppressed_share": float(inp.tv["visitors"].isna().mean()),
        "barri_months_all_5_segments_share": float((seg["completeness"] == 1).mean()),
        "barri_months_below_min_completeness_share": float((seg["completeness"] < I.MIN_COMPLETENESS).mean()),
        "t1_months": int(inp.tc["month"].nunique()) if inp.tc is not None else 0,
        "mobility_months": int(fm["month"].nunique()), "mobility_dest_barris": int(fm["dest"].nunique()),
        "mobility_segments_used": list(segments),
    }
    if inp.coverage is not None:
        short = inp.coverage[inp.coverage["n_days"] < inp.coverage["days_in_month"]]
        q["mobility_months_with_missing_days"] = short["ym"].tolist()
    if q["t4_barris"] < TM.MIN_BARRIOS or q["t4_months"] < 24:
        raise RuntimeError(f"T4 coverage too low ({q['t4_barris']} barris, {q['t4_months']} months): "
                           "check the code map (risk R3) and the tourism file")
    return q


# =========================================================================== saturated set
def define_saturated(sat_cfg: dict, vp: pd.DataFrame, flows_m: pd.DataFrame, pop: pd.DataFrame, ref_months) -> list:
    """'Already saturated' from data dated inside `ref_months` only (no look-ahead)."""
    ref = pd.DatetimeIndex(ref_months)
    vp_ref = vp[vp["month"].isin(ref)]
    method, k = sat_cfg["method"], int(sat_cfg.get("k") or 10)
    if method == "list":
        return list(sat_cfg["list"])
    exclude = []
    if method == "top_k_pressure_floor":
        mean_vis = vp_ref.groupby("barrio")["visitors"].mean()
        exclude = list(mean_vis[mean_vis < float(sat_cfg["min_mean_visitors"])].index)
    return sp.pick_saturated(flows_m[flows_m["month"].isin(ref)], pop, ref, k=k,
                             visitor_pressure=I.pressure_for_saturation(vp_ref), exclude=exclude)


# =========================================================================== runs
def run_validation(inp: Inputs, cfg: dict, segments=None, sat_cfg=None, rule=None, flows=None,
                   ref=P.REF_MONTHS, train=P.TRAIN_MONTHS, test=P.TEST_MONTHS) -> dict:
    segs = segments or cfg["segments"]
    fm = flows if flows is not None else inp.flows(segs)
    ref_m = pd.date_range(*ref, freq="MS")
    last_ref = ref_m.max()
    sat = define_saturated(sat_cfg or cfg["saturated"], inp.vp[inp.vp["month"] <= last_ref],
                           fm[fm["month"] <= last_ref], inp.pop, ref_m)
    out = P.run(inp.pop, inp.tv, inp.tc, fm, ref=ref, train=train, test=test, saturated=sat,
                weights=cfg["weights"], variants=variants_for(cfg["weights"]), k=cfg["k"], rule=rule or cfg["hit_rule"])
    out["segments"] = list(segs)
    return out


def run_weight_check(inp: Inputs, cfg: dict) -> dict:
    """FUR R2: same recipe one year earlier (train Jan-Jun 2024, test Jul-Dec 2024, saturated set from 2023)."""
    return run_validation(inp, cfg, ref=P.CHECK_REF, train=P.CHECK_TRAIN, test=P.CHECK_TEST)


def verdict(out: dict, k: int) -> dict:
    t = out["result"]["table"]
    t = t[t["k"] == k]
    main = t.iloc[0]
    base = t[t["method"].str.startswith("baseline")].iloc[0]
    return {"index_hits": int(main["hits"]), "baseline_hits": int(base["hits"]), "chance_hits": float(main["chance_hits"]),
            "index_precision": float(main["precision"]), "baseline_precision": float(base["precision"]),
            "index_beats_baseline": bool(main["hits"] > base["hits"]),
            "index_spearman": float(main["spearman_vs_growth"]), "baseline_spearman": float(base["spearman_vs_growth"]),
            "universe": int(out["result"]["objectives"]["universe_size"])}


def adjust_for_missing_days(flows_m: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """Scale each month's trips by days_in_month / days present (I17: three months have one day missing)."""
    f = coverage.assign(factor=coverage["days_in_month"] / coverage["n_days"].where(coverage["n_days"] > 0))
    fac = pd.Series(f["factor"].to_numpy(), index=pd.to_datetime(f["ym"] + "-01"))
    out = flows_m.copy()
    out["trips"] = out["trips"] * out["month"].map(fac).fillna(1.0)
    return out


def i17_check(inp: Inputs, cfg: dict, main: dict) -> dict:
    """Does correcting the three short months change anything? Spillover is a share of inbound trips, so a scaling
    that is the same for every flow of a month cancels out; this measures it instead of assuming it."""
    if inp.coverage is None:
        return {"run": False, "reason": "no coverage file"}
    short = inp.coverage.loc[inp.coverage["n_days"] < inp.coverage["days_in_month"], "ym"].tolist()
    adj = adjust_for_missing_days(inp.flows(cfg["segments"]), inp.coverage)
    alt = run_validation(inp, cfg, flows=adj)
    a, b = main["index"], alt["index"]
    dz = (a["spillover_z"] - b["spillover_z"]).abs()
    k = cfg["k"]
    top_a = set(a["eti"].where(a["eti_eligible"] & ~a["is_saturated"]).nlargest(k).index)
    top_b = set(b["eti"].where(b["eti_eligible"] & ~b["is_saturated"]).nlargest(k).index)
    return {"run": True, "months_with_missing_days": short,
            "max_abs_change_spillover_z": float(dz.max()) if dz.notna().any() else 0.0,
            "saturated_set_unchanged": sorted(main["saturated"]) == sorted(alt["saturated"]),
            "emerging_top_k_overlap": len(top_a & top_b), "k": k,
            "validation_unchanged": verdict(main, k) == verdict(alt, k)}


def sensitivity_runs(inp: Inputs, cfg: dict, main: dict, log=print) -> pd.DataFrame:
    """Index vs baseline at k under alternative choices. REPORTED, never used to pick the configuration."""
    k = cfg["k"]
    rows = [{"scenario": "as configured", "group": "main", **verdict(main, k)}]
    for rule in V.HIT_RULES:
        if rule != cfg["hit_rule"]:
            log(f"  sensitivity: hit rule = {rule}")
            rows.append({"scenario": f"hit rule = {rule}", "group": "hit rule", **verdict(run_validation(inp, cfg, rule=rule), k)})
    seg_alts = {"Internacional only": ["Internacional"],
                "visitors + Residente": sorted(set(cfg["segments"]) | {"Residente"}),
                "all non-resident visitors": ["Internacional", "Nacional", "Regional"]}
    for name, segs in seg_alts.items():
        if sorted(segs) != sorted(cfg["segments"]):
            log(f"  sensitivity: mobility segments = {segs}")
            rows.append({"scenario": f"segments: {name}", "group": "mobility segments",
                         **verdict(run_validation(inp, cfg, segments=segs), k)})
    base_sat = cfg["saturated"]
    alts = {"saturated: top 5 by pressure": {"method": "top_k_pressure", "k": 5},
            "saturated: top 15 by pressure": {"method": "top_k_pressure", "k": 15},
            "saturated: top 10 by pressure": {"method": "top_k_pressure", "k": 10},
            "saturated: Ciutat Vella only": {"method": "list", "list": list(E.CIUTAT_VELLA)}}
    vis_ref = inp.vp[inp.vp["month"].isin(pd.date_range(*P.REF_MONTHS, freq="MS"))].groupby("barrio")["visitors"].mean()
    alts["saturated: top 10 by pressure, visitors >= median"] = {"method": "top_k_pressure_floor", "k": 10,
                                                                "min_mean_visitors": float(vis_ref.median())}
    for name, s in alts.items():
        if s == {k2: base_sat.get(k2) for k2 in s}:
            continue
        log(f"  sensitivity: {name}")
        rows.append({"scenario": name, "group": "saturated set", **verdict(run_validation(inp, cfg, sat_cfg=s), k)})
    return pd.DataFrame(rows)


# =========================================================================== ranking, clusters, map
def ranking_table(out: dict, inp: Inputs, cfg: dict, levels: pd.Series, cl: Optional[dict]) -> pd.DataFrame:
    idx = out["index"]
    contrib = O.contributions(idx, cfg["weights"])
    pop = inp.pop.pivot_table(index="neighbourhood_code", columns="year", values="resident_population")
    y0, y1 = pop.columns.min(), pop.columns.max()
    t = pd.DataFrame(index=idx.index)
    t["name"] = inp.names.reindex(idx.index)
    t["district"] = [DISTRICTS[C.district_of(int(c))] for c in idx.index]
    t["residents_latest"] = pop[y1].reindex(idx.index)
    t[f"residents_change_{y0}_{y1}_pct"] = ((pop[y1] / pop[y0] - 1) * 100).reindex(idx.index).round(1)
    t["already_saturated"] = idx["is_saturated"]
    t["eligible"] = idx["eti_eligible"]
    t["eti"] = idx["eti"]
    t["rank_all"] = idx["eti_rank_all"]
    t["emerging_rank"] = idx["eti_emerging_rank"]
    t["risk_level"] = levels.reindex(idx.index).astype(str)
    for c in ("pressure_z", "growth_z", "mix_z", "spillover_z"):
        t[c] = idx[c]
    t = t.join(contrib)
    t["drivers"] = O.drivers_text(contrib).reindex(idx.index)
    t["visitors_per_resident"] = idx["visitor_pressure"]
    t["pressure_growth_pct"] = idx["growth_pct"]
    t["intl_share_change_rel_pp"] = idx["d_intl_rel_pp"]
    t["tourist_share_change_rel_pp"] = idx["d_tourist_rel_pp"]
    t["spill_share_from_saturated"] = out["spillover"]["spill_share"].reindex(idx.index)
    t["spill_censoring"] = idx["spill_censoring"]
    t["n_components"] = idx["eti_n_components"]
    if cl is not None:
        t = t.join(cl["assignments"][["cluster", "cluster_label", "assigned_not_fitted"]])
    t.index.name = "neighbourhood_code"
    return t.sort_values(["eligible", "eti"], ascending=[False, False])


def build_clusters(idx: pd.DataFrame) -> Optional[dict]:
    try:
        return CL.cluster_barris(idx)
    except ValueError as e:                       # too few complete barris
        return {"error": str(e)}


# =========================================================================== charts
def _style(ax, grid_axis="x"):
    ax.figure.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(colors=GRAY, length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    return plt


def fig_precision(table: pd.DataFrame, title: str, path):
    """Hits in the top k: index (accent) vs baseline (grey), chance as a tick."""
    plt = _plt()
    main_name = table["method"].iloc[0]
    ks = sorted(table["k"].unique())
    x = np.arange(len(ks)); w = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for off, name, col in ((-w / 2, main_name, BLUE), (w / 2, "baseline (current pressure)", GRAY)):
        vals = [table[(table.method == name) & (table.k == k)]["hits"].iloc[0] for k in ks]
        bars = ax.bar(x + off, vals, w, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{int(v)}", ha="center", va="bottom", fontsize=9, color=INK2)
    ch = [table[table.k == k]["chance_hits"].iloc[0] for k in ks]
    ax.scatter(x, ch, marker="_", s=900, color=INK, zorder=3, label="expected by chance")
    ax.set_xticks(x, [f"top {k}" for k in ks]); ax.set_ylabel("hits (barris with real growth)", color=INK2, fontsize=9)
    _style(ax, "y"); ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor=SURFACE); plt.close(fig)


def fig_variants(table: pd.DataFrame, k: int, title: str, path):
    plt = _plt()
    t = table[table.k == k].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(t) + 1.2))
    cols = [BLUE if i == 0 else (GRAY if m.startswith("baseline") else LIGHT_BLUE) for i, m in enumerate(t["method"])]
    ax.barh(t["method"][::-1], t["hits"][::-1], color=cols[::-1])
    ax.axvline(t["chance_hits"].iloc[0], color=INK, lw=1, ls=(0, (3, 2)))
    ax.text(t["chance_hits"].iloc[0], len(t) - 0.4, " chance", color=INK2, fontsize=8, va="bottom")
    for i, v in enumerate(t["hits"][::-1]):
        ax.text(v + 0.08, i, f"{int(v)}", va="center", fontsize=9, color=INK2)
    ax.set_xlabel(f"hits in the top {k}", color=INK2, fontsize=9); _style(ax, "x")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor=SURFACE); plt.close(fig)


def fig_scatter(out: dict, names: pd.Series, k: int, path):
    """Index on 2024 data (x) against relative growth of visitor pressure in Jan-Aug 2025 (y)."""
    plt = _plt()
    res, idx = out["result"], out["index"]
    u = res["universe"]
    x = idx.loc[u, "eti"]; y = out["truth"].loc[u, "growth_rel_log"] * 100
    hits = res["hits"].reindex(u).fillna(False).astype(bool)
    top = set(res["objectives"]["index_top"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(x[~hits], y[~hits], s=28, color=GRAY, alpha=0.7, label="other barris", edgecolor="none")
    ax.scatter(x[hits], y[hits], s=34, color=BLUE, label="hit (real 2025 growth)", edgecolor="none")
    for c in u:
        if c in top:
            ax.scatter(x[c], y[c], s=90, facecolor="none", edgecolor=INK, lw=0.9)
    for c in x.loc[list(top)].nlargest(5).index:
        ax.annotate(textwrap.shorten(str(names.get(c, c)), 26, placeholder="..."), (x[c], y[c]), xytext=(5, 4),
                    textcoords="offset points", fontsize=7.5, color=INK2)
    rho = spearmanr(x, y)[0]
    ax.set_xlabel("Emerging Touristification Index, built on 2023-2024 (z units)", color=INK2, fontsize=9)
    ax.set_ylabel("relative growth of visitors per resident,\nJan-Aug 2025 vs 2024 (log points x100)", color=INK2, fontsize=9)
    ax.axhline(0, color=BASE, lw=0.8); _style(ax, "both")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")
    ax.set_title(f"Index vs what happened in 2025 (Spearman {rho:.2f}; circled = index top {k})", loc="left",
                 color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor=SURFACE); plt.close(fig)


def fig_sensitivity(sens: pd.DataFrame, k: int, path):
    plt = _plt()
    s = sens.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(s) + 1.3))
    yy = np.arange(len(s))[::-1]
    for y, (_, r) in zip(yy, s.iterrows()):
        ax.plot([r.baseline_hits, r.index_hits], [y, y], color=BASE, lw=2, zorder=1)
    ax.scatter(s["baseline_hits"], yy, color=GRAY, s=46, label="baseline", zorder=2)
    ax.scatter(s["index_hits"], yy, color=BLUE, s=46, label="index", zorder=3)
    ax.scatter(s["chance_hits"], yy, color=INK, marker="|", s=120, label="chance", zorder=2)
    ax.set_yticks(yy, s["scenario"]); ax.set_xlabel(f"hits in the top {k}", color=INK2, fontsize=9)
    _style(ax, "x"); ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower right")
    ax.set_title("Is the verdict robust to our choices? (reported, not used to choose)", loc="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor=SURFACE); plt.close(fig)


def fig_top_emerging(rank: pd.DataFrame, path, n: int = 15):
    plt = _plt()
    t = rank[rank["eligible"] & ~rank["already_saturated"]].nlargest(n, "eti")[::-1]
    comps = [("c_pressure", "pressure", "#0d366b"), ("c_growth", "growth", "#2a78d6"),
             ("c_mix", "visitor mix", "#86b6ef"), ("c_spill", "spillover", GRAY)]
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(t) + 1.4))
    labels = [textwrap.shorten(f"{r['name']}", 34, placeholder="...") for _, r in t.iterrows()]
    pos = np.zeros(len(t)); neg = np.zeros(len(t))
    for col, lab, colr in comps:
        v = t[col].fillna(0).to_numpy()
        left = np.where(v >= 0, pos, neg)
        ax.barh(labels, v, left=left, color=colr, label=lab, height=0.68, edgecolor=SURFACE, linewidth=0.6)
        pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
    ax.scatter(t["eti"], labels, color=INK, s=14, zorder=3, label="index")
    ax.axvline(0, color=BASE, lw=0.8); _style(ax, "x")
    ax.set_xlabel("contribution to the index (z units)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.set_title(f"Top {len(t)} emerging barris and what drives them", loc="left", color=INK, fontsize=11, pad=24)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor=SURFACE); plt.close(fig)


def fig_clusters(cl: dict, path):
    plt = _plt()
    prof = cl["profiles"]
    feats = cl["features"]
    M = prof[feats].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(prof) + 1.6))
    lim = max(1.0, np.nanmax(np.abs(M)))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(feats)), [f.replace("_z", "").replace("spillover", "spill") for f in feats], fontsize=9)
    ax.set_yticks(range(len(prof)), [f"{i}: {textwrap.shorten(str(l), 40, placeholder='...')} (n={n})"
                                     for i, l, n in zip(prof.index, prof["label"], prof["n"])], fontsize=8.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(M[i, j]) > lim * 0.6 else INK)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    q = cl["quality"]
    ax.set_title(f"Cluster centres (z units); k={q['k']}, silhouette {q['silhouette']:.2f}: {q['verdict']}",
                 loc="left", color=INK, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    fig.set_facecolor(SURFACE)
    fig.tight_layout(); fig.savefig(path, dpi=170, facecolor=SURFACE); plt.close(fig)


# =========================================================================== profile sheets (WBS 1.4.10)
def select_profiles(rank: pd.DataFrame, which: str, max_n: int) -> list:
    at_risk = rank[rank["risk_level"].isin(list(O.AT_RISK))].sort_values("eti", ascending=False)
    if which == "at_risk":
        sel = at_risk
    elif which == "at_risk_and_saturated":
        sel = pd.concat([at_risk, rank[rank["already_saturated"]].sort_values("eti", ascending=False)])
    else:
        sel = rank.sort_values("eti", ascending=False)
    return list(sel.index[:max_n])


def origin_shares(flows_m: pd.DataFrame, dest: str, months, top: int = 5) -> pd.Series:
    f = flows_m[(flows_m["dest"] == dest) & flows_m["month"].isin(pd.DatetimeIndex(months))]
    tot = f["trips"].sum()
    if tot <= 0:
        return pd.Series(dtype=float)
    return (f.groupby("origin")["trips"].sum() / tot).nlargest(top)


def profile_sheets(codes: list, rank: pd.DataFrame, out: dict, inp: Inputs, cfg: dict, path_pdf, png_dir=None,
                   mode: str = "real") -> pd.DataFrame:
    """One A4 page per barri: who it is, its risk, why (components), how it moved, and where its visitors come from."""
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    vp, cp = inp.vp, inp.cp
    fm = inp.flows(cfg["segments"])
    sat = set(out["saturated"])
    train = pd.date_range(*P.TRAIN_MONTHS, freq="MS")
    test0 = pd.Timestamp(P.TEST_MONTHS[0])
    facts = []
    Path(path_pdf).parent.mkdir(parents=True, exist_ok=True)
    if png_dir:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
    with PdfPages(path_pdf) as pdf:
        for code in codes:
            r = rank.loc[code]
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.set_facecolor(SURFACE)
            gs = fig.add_gridspec(4, 2, height_ratios=[0.62, 1.2, 1.2, 1.2], hspace=0.58, wspace=0.62,
                                  left=0.13, right=0.94, top=0.95, bottom=0.07)
            # header
            hx = fig.add_subplot(gs[0, :]); hx.set_axis_off()
            hx.set_position([0.09, hx.get_position().y0, 0.85, hx.get_position().height])
            hx.text(0, 0.98, f"{r['name']}  ·  {code}", fontsize=17, color=INK, va="top", weight="bold")
            hx.text(0, 0.70, f"{r['district']}  ·  {int(r['residents_latest']):,} residents".replace(",", "."),
                    fontsize=10.5, color=INK2, va="top")
            lvl = "Already saturated" if r["already_saturated"] else r["risk_level"]
            em = f"emerging rank {int(r['emerging_rank'])}" if pd.notna(r["emerging_rank"]) else "not ranked as emerging"
            hx.text(0, 0.46, f"Risk level: {lvl}   ·   index {r['eti']:+.2f}   ·   {em}", fontsize=11.5, color=BLUE, va="top")
            cl_txt = f"Type: {r['cluster_label']}" if "cluster_label" in r and isinstance(r.get("cluster_label"), str) else ""
            hx.text(0, 0.24, textwrap.fill(f"Why: {r['drivers']}.  {cl_txt}", 105), fontsize=9.5, color=INK, va="top")
            # components
            ax = fig.add_subplot(gs[1, 0])
            comp = [("pressure_z", "pressure"), ("growth_z", "growth"), ("mix_z", "mix"),
                    ("spillover_z", "spillover")]
            vals = [r[c] for c, _ in comp]
            ax.barh([l for _, l in comp][::-1], [0 if pd.isna(v) else v for v in vals][::-1],
                    color=[BLUE if (pd.notna(v) and v > 0) else GRAY for v in vals][::-1])
            for i, v in enumerate(vals[::-1]):
                ax.text(0 if pd.isna(v) else v, i, " n/a" if pd.isna(v) else f" {v:+.1f}", va="center", fontsize=8.5, color=INK2,
                        ha="left" if (pd.isna(v) or v >= 0) else "right")
            lo, hi = np.nanmin([0] + [v for v in vals if pd.notna(v)]), np.nanmax([0] + [v for v in vals if pd.notna(v)])
            ax.set_xlim(lo - 0.25 * (hi - lo + 1), hi + 0.3 * (hi - lo + 1))
            ax.axvline(0, color=BASE, lw=0.8); _style(ax, "x")
            ax.set_title("Components (z units; 0 = typical barri)", loc="left", fontsize=9.5, color=INK)
            # origins
            ax = fig.add_subplot(gs[1, 1])
            o = origin_shares(fm, code, train)
            if len(o):
                labs = [textwrap.shorten(str(inp.names.get(c, c)), 20, placeholder="...") for c in o.index][::-1]
                ax.barh(labs, (o * 100).to_numpy()[::-1], color=[BLUE if c in sat else GRAY for c in o.index][::-1])
                for i, v in enumerate((o * 100).to_numpy()[::-1]):
                    ax.text(v, i, f" {v:.1f}%", va="center", fontsize=8, color=INK2)
                ax.set_xlim(0, float(o.max()) * 100 * 1.3)
            _style(ax, "x")
            ax.set_title("Where visitor trips come from (2024)\nblue = already saturated barri", loc="left", fontsize=9.5, color=INK)
            # pressure over time
            ax = fig.add_subplot(gs[2, :])
            b = vp[vp["barrio"] == code].sort_values("month")
            ax.plot(b["month"], b["visitor_pressure"], color=BLUE, lw=1.8, label="this barri")
            if cp is not None:
                c2 = cp.sort_values("month")
                ax2 = ax.twinx()
                ax2.plot(c2["month"], c2["visitor_pressure"], color=GRAY, lw=1.2, ls=(0, (3, 2)), label="city (right axis)")
                ax2.tick_params(colors=GRAY, length=0, labelsize=8)
                for s in ax2.spines.values():
                    s.set_visible(False)
            ax.axvspan(test0, b["month"].max() if len(b) else test0, color=GRID, alpha=0.5, lw=0)
            ax.text(test0, ax.get_ylim()[1], " 2025: validation period", fontsize=8, color=INK2, va="top")
            _style(ax, "y")
            ax.set_title("Unique visitors per resident, per month (city on its own scale, dashed)", loc="left", fontsize=9.5, color=INK)
            # mix over time
            ax = fig.add_subplot(gs[3, :])
            ok = b["visitors"] > 0
            ax.plot(b.loc[ok, "month"], b.loc[ok, "intl"] / b.loc[ok, "visitors"] * 100, color=BLUE, lw=1.6, label="international share")
            ax.plot(b.loc[ok, "month"], b.loc[ok, "tourist"] / b.loc[ok, "visitors"] * 100, color="#0d366b", lw=1.6, label="tourist share")
            if cp is not None:
                ax.plot(c2["month"], c2["intl"] / c2["visitors"] * 100, color=BLUE, lw=1, ls=(0, (3, 2)), alpha=0.7, label="city, international")
                ax.plot(c2["month"], c2["tourist"] / c2["visitors"] * 100, color="#0d366b", lw=1, ls=(0, (3, 2)), alpha=0.7, label="city, tourist")
            _style(ax, "y")
            ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
            ax.set_ylabel("% of unique visitors", color=INK2, fontsize=8.5)
            ax.set_title("Visitor mix (dashed = city)", loc="left", fontsize=9.5, color=INK)
            # footer
            chg = [c for c in rank.columns if c.startswith("residents_change_")][0]
            notes = [f"residents {chg.split('_')[2]}-{chg.split('_')[3]}: {r[chg]:+.1f}%",
                     f"mobility censoring {r['spill_censoring']:.0%}" if pd.notna(r["spill_censoring"]) else "mobility censoring n/a",
                     f"components available: {int(r['n_components'])}/4"]
            if abs(r[chg]) >= 10:
                notes.append("large population change: per-resident ratios partly reflect residents (risk R9)")
            fig.text(0.09, 0.022, "  ·  ".join(notes), fontsize=7.5, color=INK2)
            fig.text(0.09, 0.009, ("SYNTHETIC DATA - not a result.  " if mode == "synthetic" else "") +
                     "Team 101C RADAR-BCN · index built on data up to Dec 2024 · confidential: derived from Telefónica Smart Steps",
                     fontsize=7, color=GRAY)
            pdf.savefig(fig, facecolor=SURFACE)
            if png_dir:
                fig.savefig(Path(png_dir) / f"profile_{code}.png", dpi=110, facecolor=SURFACE)
            plt.close(fig)
            facts.append({"neighbourhood_code": code, "name": r["name"], "risk_level": lvl, "eti": r["eti"],
                          "drivers": r["drivers"], "top_origins": "; ".join(f"{inp.names.get(c, c)} {v:.0%}" for c, v in o.items())})
    return pd.DataFrame(facts)


# =========================================================================== bundle
def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return x


def zip_dir(src: Path, dest: Path, skip=("_inputs",)) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file() and not any(s in p.parts for s in skip) and p != dest:
                zf.write(p, p.relative_to(src))
    return dest


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    def cell(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.2f}".rstrip("0").rstrip(".")
        return str(v).replace("|", "/")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)
