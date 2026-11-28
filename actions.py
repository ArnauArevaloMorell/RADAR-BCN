"""RADAR-BCN | Alert levels and recommended measures for each barri in each critical window.

Two signals per window, as percentiles among the RATED barris (>= 5,000 residents, no data-quality flag):
  peak   expected load in the window = current visitors per resident (anchor) x forecast rise
  surge  forecast rise minus the city's (median rated barri)
Levels (action_config.json, version 2 of 28/11/2026). The headline is how much busier than its AVERAGE DAY the barri
will be (ordinary days of the year before the forecast date): the centre always has more people, so what matters is
whether a barri is above its own average. Version 2 keeps the version-1 rules and adds that gate:
  ACT      >= +10% vs its average day and (load >= p90 and rising more than the city, or surge >= p95)
  PREPARE  >= +10% and (load >= p75 and rising, or surge >= p90), or >= +50% vs its average day
  WATCH    >= +10%, or rising faster than most while above its average, or load >= p90 (always busy)
  NORMAL   otherwise.            Windows forecast with low confidence are PROVISIONAL.

Validation on the 2024-2025 backtest: the levels a forecast gives vs the levels the actual outcome would have given,
for RADAR, for "last year" (B2) and for the "usual suspects" (no forecast: current load only, which is what a static
pressure map shows). Percentiles, levels and percentage points only; no counts (risk R10).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = ("normal", "watch", "prepare", "act")
ALERT = ("prepare", "act")


def context(kind: str, key: str, host) -> str:
    if kind == "event":
        return "event_host" if bool(host) else "event_nearby"
    return key if key in ("summer", "easter", "christmas") else "other"


def assign(df: pd.DataFrame, pred_col: str | None, rated: set, cfg: dict) -> pd.DataFrame:
    """Levels for every (target, lead) group. pred_col=None gives the usual-suspects map: no forecast, the most
    loaded barris now are alerted every window (ACT >= p90, PREPARE >= p75 of current load).

    vs_average_pct = how much busier than its AVERAGE DAY (ordinary days of the year before the cutoff) the barri is
    expected to be: (anchor x forecast rise) / average day. Rules (action_config.json, version 2 = version 1 gated):
      ACT      >= +10% vs its average day and (load >= p90 and surge >= p50, or surge >= p95)
      PREPARE  >= +10% and (load >= p75 and surge >= p50, or surge >= p90), or >= +50% vs its average day
      WATCH    >= +10%, or (surge >= p75 and above its average), or load >= p90 (always busy)"""
    lv = cfg["levels"]
    out = []
    for _, g in df.groupby(["target", "lead"], sort=False):
        g = g.copy()
        r = g["barri"].isin(rated) & g["anchor_log"].notna()
        pred = g[pred_col].astype(float) if pred_col else pd.Series(0.0, index=g.index)
        r &= pred.notna()
        peak = g["anchor_log"] + pred
        g["peak_pct"] = peak.where(r).rank(pct=True)
        med = pred[r].median()
        g["rise_vs_city_pp"] = ((np.exp(pred) - np.exp(med)) * 100).where(r)
        flat = pred_col is None or pred[r].std() < 1e-12
        g["surge_pct"] = np.nan if flat else (pred - med).where(r).rank(pct=True)
        yl = g["year_log"] if "year_log" in g else pd.Series(np.nan, index=g.index)
        g["vs_average_pct"] = ((np.exp(peak - yl) - 1) * 100).where(r)
        pk, su, va = g["peak_pct"].fillna(0), g["surge_pct"].fillna(0), g["vs_average_pct"].fillna(0)
        if pred_col is None:
            g["level"] = np.select([pk >= lv["act"]["usual_peak_pct_min"], pk >= lv["prepare"]["usual_peak_pct_min"]],
                                   ["act", "prepare"], "normal")
        else:
            a, p, w = lv["act"], lv["prepare"], lv["watch"]
            gate = va >= lv["gate_vs_average_min"]
            g["level"] = np.select(
                [gate & (((pk >= a["peak_pct_min"]) & (su >= a["surge_pct_min"])) | (su >= a["or_surge_pct_min"])),
                 (gate & (((pk >= p["peak_pct_min"]) & (su >= p["surge_pct_min"])) | (su >= p["or_surge_pct_min"])))
                 | (va >= p["or_vs_average_min"]),
                 gate | ((su >= w["surge_pct_min"]) & (va > 0)) | (pk >= w["or_peak_pct_min"])],
                ["act", "prepare", "watch"], "normal")
        g.loc[~r, "level"] = "not rated"
        out.append(g)
    return pd.concat(out) if out else df.assign(peak_pct=np.nan, surge_pct=np.nan, rise_vs_city_pp=np.nan,
                                                vs_average_pct=np.nan, level="not rated")


def measures(level: str, ctx: str, cfg: dict) -> list[str]:
    m = cfg["measures"]
    if level == "watch":
        return m["watch"]["any"]
    if level in ("prepare", "act"):
        return m[level].get(ctx, m[level]["other"])
    return []


# =========================================================================== validation
def _sets(lv: pd.DataFrame) -> dict:
    return {t: set(g.loc[g["level"].isin(ALERT), "barri"]) for t, g in lv.groupby("target", sort=False)}


def validate(bt: pd.DataFrame, rated: set, cfg: dict, n_boot: int = 4000, seed: int = 3) -> dict:
    """Forecast alerts (PREPARE+ACT) vs the alerts the actual outcome gives, at the validation lead."""
    L = cfg["validation"]["lead"]
    b = bt[(bt["lead"] == L) & bt["y"].notna()].copy()
    if b.empty:
        return {"n_windows": 0}
    actual = _sets(assign(b, "y", rated, cfg))
    static = _sets(assign(b, None, rated, cfg))
    models = {"RADAR": _sets(assign(b, "RADAR", rated, cfg)), "last year": _sets(assign(b, "B2 own last year", rated, cfg)),
              "usual suspects": static}
    targets = list(actual)
    rows = []
    for t in targets:
        A, S = actual[t], static[t]
        new = A - S
        for m, sets in models.items():
            F = sets.get(t, set())
            rows.append({"target": t, "model": m, "alerts": len(F), "actual_alerts": len(A), "hits": len(F & A),
                         "new_hotspots": len(new), "new_hits": len(F & new)})
    per = pd.DataFrame(rows)

    def micro(d):
        return {"precision": d["hits"].sum() / max(d["alerts"].sum(), 1), "recall": d["hits"].sum() / max(d["actual_alerts"].sum(), 1),
                "new_recall": d["new_hits"].sum() / max(d["new_hotspots"].sum(), 1),
                "alerts_per_window": d["alerts"].mean(), "new_hotspots": int(d["new_hotspots"].sum()),
                "new_hits": int(d["new_hits"].sum())}

    summary = {m: micro(per[per["model"] == m]) for m in models}
    # bootstrap over windows: new-hotspot recall, RADAR minus last year
    rng = np.random.default_rng(seed)
    piv = per.pivot_table(index="target", columns="model", values=["new_hits", "new_hotspots"], aggfunc="sum")
    tt = np.array(piv.index)
    diffs = []
    for _ in range(n_boot):
        s = rng.choice(len(tt), len(tt), replace=True)
        den = piv["new_hotspots"]["RADAR"].to_numpy()[s].sum()
        if den == 0:
            continue
        diffs.append((piv["new_hits"]["RADAR"].to_numpy()[s].sum() - piv["new_hits"]["last year"].to_numpy()[s].sum()) / den)
    ci = [float(np.quantile(diffs, 0.05)), float(np.quantile(diffs, 0.95))] if diffs else [np.nan, np.nan]
    return {"n_windows": len(targets), "lead": L, "summary": summary, "per_window": per,
            "new_recall_radar_minus_last_year_ci90": ci}


# =========================================================================== insights
def recurring(levels: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Barris at PREPARE or ACT in at least min_share of the windows where they were rated."""
    r = levels[levels["level"] != "not rated"]
    g = r.assign(alert=r["level"].isin(ALERT)).groupby("barri").agg(windows=("target", "nunique"), alerts=("alert", "sum"))
    g["share"] = g["alerts"] / g["windows"]
    return g[g["share"] >= min_share].sort_values(["share", "alerts"], ascending=False).reset_index()


def beyond_usual(forecast_levels: pd.DataFrame, static_levels: pd.DataFrame) -> pd.DataFrame:
    """Barris the forecast alerts (PREPARE/ACT) in a window where the usual-suspects map does not."""
    f = forecast_levels[forecast_levels["level"].isin(ALERT)][["target", "barri", "level", "rise_vs_city_pp"]]
    s = static_levels[static_levels["level"].isin(ALERT)][["target", "barri"]].assign(static=True)
    m = f.merge(s, on=["target", "barri"], how="left")
    return m[m["static"].isna()].drop(columns="static").reset_index(drop=True)
