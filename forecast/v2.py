"""RADAR-BCN | Model v2 and the coverage measure (rules: config/forecast_v2_config.json, fixed before any real run).

Model v2 = model v1 (forecast/v1.py) with five changes, each from first principles, none tuned on real data:
  1. weekday-fair last year   last year's uplift is measured against an anchor weighted by LAST year's window
                              weekdays (v1 used this year's), so a Saturday edition is compared with Saturdays
  2. every past edition       mean, beyond the city, of every earlier edition in the data (1 and 2 years before)
  3. weekend mix              weekend profile x (weekend share of the window - 2/7)
  4. event neighbours         exp(-d / near_event_km), d = centroid distance to the host barri (events only)
  5. weighted training        critical-window rows weigh, in total, as much as the ordinary weeks

Coverage: if the city can reinforce k barris before a window, which share of the extra visitors does each strategy
cover? Extra visitors = residents x (visitors per resident in the window - on the barri's average day), positive part.
Only shares, ranks and correlations leave this module (risk R10).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import v1 as F

V2 = "RADAR v2"
V1 = "RADAR"
MODELS_V2 = F.MODELS + (V2,)


# =========================================================================== targets with two earlier editions
def add_second_edition(t: pd.DataFrame, wins: pd.DataFrame | None) -> pd.DataFrame:
    """Adds a2_start/a2_end: the same window two years earlier (critical windows by key, weeks 728 days earlier)."""
    t = t.copy()
    t["a2_start"], t["a2_end"] = pd.NaT, pd.NaT
    wk = t["kind"] == "week"
    t.loc[wk, "a2_start"] = t.loc[wk, "start"] - pd.Timedelta(days=728)
    t.loc[wk, "a2_end"] = t.loc[wk, "end"] - pd.Timedelta(days=728)
    if wins is not None and (~wk).any():
        prev = wins[["key", "year", "start", "end"]].drop_duplicates(["key", "year"]).set_index(["key", "year"])
        for i in t.index[~wk]:
            k = (t.at[i, "key"], int(t.at[i, "year"]) - 2)
            if k in prev.index:
                t.at[i, "a2_start"], t.at[i, "a2_end"] = prev.loc[k, "start"], prev.loc[k, "end"]
    t["a2_start"] = pd.to_datetime(t["a2_start"])
    t["a2_end"] = pd.to_datetime(t["a2_end"])
    return t


def targets_v2(wins: pd.DataFrame, first_day, last_day, weeks: bool = True) -> pd.DataFrame:
    return add_second_edition(F.targets(wins, first_day, last_day, weeks), wins)


# =========================================================================== geometry: distance to the host barri
def centroid_km(geojson_path) -> pd.DataFrame:
    """Barri x barri distance (km) between polygon centroids (largest ring), local projection."""
    from events import model as EV
    geo = EV.load_geometry(geojson_path)
    xy = geo.km(geo.centroid["lon"], geo.centroid["lat"])
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    return pd.DataFrame(d, index=geo.centroid.index, columns=geo.centroid.index)


# =========================================================================== examples
def _edition(p: F.Panel, a_start, a_end, lead: int, anchor_days: int, min_cov: float, fallback: bool):
    """Uplift of an earlier edition vs ITS OWN anchor, weighted by ITS OWN weekdays: (barri, city)."""
    if pd.isna(a_start):
        return np.full(len(p.barris), np.nan), np.nan
    wc = F._weekday_counts(p, a_start, a_end)
    anc, anc_c = F.anchor_level(p, a_start - pd.Timedelta(days=lead), anchor_days, wc, fallback)
    lv, lc = F.window_level(p, a_start, a_end, min_cov)
    return lv - anc, lc - anc_c


def examples_v2(p: F.Panel, tg: pd.DataFrame, lead: int, anchor_days: int = 28, min_cov: float = 0.8,
                fallback: bool = False, dist: pd.DataFrame | None = None, near_km: float = 1.5) -> pd.DataFrame:
    """v1 examples (forecast.examples, unchanged) plus the v2 columns, all known at the cutoff."""
    if "a2_start" not in tg:
        tg = tg.assign(a2_start=pd.NaT, a2_end=pd.NaT)
    ex = F.examples(p, tg, lead, anchor_days, min_cov, fallback)
    if ex.empty:
        return ex
    rows = []
    barris = np.array(p.barris)
    for _, t in tg.iterrows():
        e1, e1c = _edition(p, t["a_start"], t["a_end"], lead, anchor_days, min_cov, fallback)
        e2, e2c = _edition(p, t["a2_start"], t["a2_end"], lead, anchor_days, min_cov, fallback)
        rel = np.vstack([e1 - e1c, e2 - e2c])
        n_ed = np.isfinite(rel).sum(axis=0)
        ly_avg_rel = np.where(n_ed > 0, np.nansum(rel, axis=0) / np.maximum(n_ed, 1), np.nan)
        cs = [v for v in (e1c, e2c) if np.isfinite(v)]
        city = float(np.mean(cs)) if cs else np.nan
        wc = F._weekday_counts(p, t["start"], t["end"])
        near = np.zeros(len(barris))
        if t["kind"] == "event" and dist is not None and str(t["scope"]) in dist.index:
            d = dist.loc[str(t["scope"])].reindex(barris).to_numpy(float)
            near = np.where(np.isfinite(d), np.exp(-d / near_km), 0.0)
            near[barris == str(t["scope"])] = 0.0
        rows.append(pd.DataFrame({"target": t["target"], "barri": barris, "ly1_dw": e1, "ly1_dw_city": e1c,
                                  "ly_avg_rel": ly_avg_rel, "editions": np.isfinite(rel).sum(axis=0).astype(float),
                                  "ly_city_v2": city, "weekend_share": (wc[5] + wc[6]) / wc.sum(), "near_event": near}))
    add = pd.concat(rows, ignore_index=True).drop_duplicates(["target", "barri"])
    out = ex.merge(add, on=["target", "barri"], how="left")
    assert len(out) == len(ex)
    return out


# =========================================================================== model
DIFF_FEATURES_V2 = ["ly_rel", "ly_rel_period", "ly_rel_event", "ly_missing", "two_editions", "trend_rel", "intl_c",
                    "weekend_c", "weekend_mix", "host", "host_event", "near_event", "log_pop"]


def _design_v2(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    ly_rel = df["ly_avg_rel"].fillna(0.0)
    X["ly_rel"] = ly_rel
    X["ly_rel_period"] = ly_rel * df["is_period"]
    X["ly_rel_event"] = ly_rel * df["is_event"]
    X["ly_missing"] = (df["editions"].fillna(0) == 0).astype(float)
    X["two_editions"] = (df["editions"].fillna(0) >= 2).astype(float)
    X["trend_rel"] = df["trend_rel"].fillna(0.0)
    g = df.groupby(["target", "lead"])
    X["intl_c"] = (df["intl_share"] - g["intl_share"].transform("mean")).fillna(0.0)
    X["weekend_c"] = (df["weekend"] - g["weekend"].transform("mean")).fillna(0.0)
    X["weekend_mix"] = X["weekend_c"] * (df["weekend_share"].fillna(2 / 7) - 2 / 7)
    X["host"] = df["host"]
    X["host_event"] = df["host"] * df["is_event"]
    X["near_event"] = df["near_event"].fillna(0.0)
    X["log_pop"] = (df["log_pop"] - df["log_pop"].mean()).fillna(0.0)
    return X[DIFF_FEATURES_V2]


def critical_weights(d: pd.DataFrame) -> np.ndarray:
    """Weeks weigh 1; critical-window rows weigh (week rows / critical rows), so both halves weigh the same."""
    crit = (d["kind"] != "week").to_numpy()
    n_c, n_w = crit.sum(), (~crit).sum()
    w = np.ones(len(d))
    if n_c and n_w:
        w[crit] = n_w / n_c
    return w


class RadarV2:
    """City part: mean city uplift over the earlier editions (weekday-fair). Barri part: weighted ridge on the
    v2 features of the uplift beyond the city."""

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def fit(self, tr: pd.DataFrame):
        from sklearn.linear_model import Ridge
        d = tr.dropna(subset=["y", "y_city"])
        X = _design_v2(d)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1).fillna(1)
        self.m = Ridge(alpha=self.alpha).fit(((X - self.mu) / self.sd).to_numpy(), (d["y"] - d["y_city"]).to_numpy(),
                                             sample_weight=critical_weights(d))
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        X = _design_v2(te)
        return te["ly_city_v2"].fillna(0.0).to_numpy() + self.m.predict(((X - self.mu) / self.sd).to_numpy())

    def coefficients(self) -> pd.Series:
        return pd.Series(self.m.coef_, index=DIFF_FEATURES_V2)


def predict_all_v2(train: pd.DataFrame, test: pd.DataFrame, alpha: float) -> dict:
    out = F.predict_all(train, test, alpha)          # B0, B1, B2, RADAR (v1), exactly as in forecast/v1.py
    ok = train.dropna(subset=["y"])
    out[V2] = RadarV2(alpha).fit(ok).predict(test) if len(ok) >= 200 else out["B2 own last year"]
    return out


def backtest_v2(ex: pd.DataFrame, eval_years, alpha: float = 3.0, eval_kinds=("period", "event")) -> pd.DataFrame:
    """forecast.backtest with RADAR v2 added: same rolling origin, same training rows."""
    ev = ex[ex["kind"].isin(eval_kinds) & ex["year"].isin(eval_years) & ex["y"].notna()]
    res = []
    for (tgt, lead), te in ev.groupby(["target", "lead"], sort=False):
        cutoff = te["cutoff"].iloc[0]
        tr = ex[(ex["lead"] == lead) & (ex["end"] < cutoff)]
        preds = predict_all_v2(tr, te, alpha)
        r = te[["target", "key", "kind", "year", "lead", "barri", "y", "y_city", "host", "anchor_log", "year_log"]].copy()
        r["n_train_windows"] = tr["target"].nunique()
        for m, v in preds.items():
            r[m] = v
        res.append(r)
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


# =========================================================================== coverage
def coverage(bt: pd.DataFrame, pop: pd.Series, rated, k: int, lead: int, hot_pct: float = 25.0,
             models=(V2, V1, "B2 own last year")) -> pd.DataFrame:
    """One row per window and two questions, each with its natural ranking:
    extra pressure  share of the extra visitors (above each barri's average day) in the k barris picked by forecast
                    extra visitors (models), by average-day visitors (Static map), by actual extra (Best possible);
    hotspots        share of the barris >= hot_pct above their average day found among the k picked by forecast %
                    vs the average day (models), by average-day visitors per resident (Static map: the usual
                    intensity map), by the actual % (Best possible)."""
    names = {V2: "RADAR v2", V1: "RADAR v1", "B2 own last year": "Last year"}
    b = bt[(bt["lead"] == lead) & bt["barri"].isin(set(rated))].dropna(subset=["y", "anchor_log", "year_log"])
    rows = []
    for t, g in b.groupby("target", sort=False):
        res = pop.reindex(g["barri"]).to_numpy(float)
        avg = np.exp(g["year_log"].to_numpy())
        act = np.exp(g["y"].to_numpy() + g["anchor_log"].to_numpy())
        extra = np.clip(res * (act - avg), 0, None)
        if not np.isfinite(extra).all() or extra.sum() <= 0 or len(g) <= k:
            continue
        rel_act = np.log(act / avg)
        hot = (act / avg - 1) * 100 >= hot_pct
        share = lambda score: float(extra[np.argsort(-score, kind="stable")[:k]].sum() / extra.sum())
        recall = lambda score: (float(hot[np.argsort(-score, kind="stable")[:k]].sum() / hot.sum()) if hot.sum() else np.nan)
        r = {"target": t, "key": g["key"].iloc[0], "kind": g["kind"].iloc[0], "year": int(g["year"].iloc[0]), "k": k,
             "n_barris": len(g), "n_hotspots": int(hot.sum())}
        fc = {names.get(m, m): g[m].to_numpy() + g["anchor_log"].to_numpy() for m in models if m in g}   # forecast log level
        absolute = {s: res * (np.exp(v) - avg) for s, v in fc.items()}
        relative = {s: v - g["year_log"].to_numpy() for s, v in fc.items()}
        absolute["Static map"], relative["Static map"] = res * avg, g["year_log"].to_numpy()
        absolute["Best possible"], relative["Best possible"] = extra, rel_act
        clean = lambda v: np.nan_to_num(np.asarray(v, float), nan=-np.inf)
        for s in absolute:
            r[s] = share(clean(absolute[s]))
            r[f"{s} · hotspots"] = recall(clean(relative[s]))
        r["Random"] = k / len(g)
        r["Random · hotspots"] = k / len(g) if hot.sum() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def paired_cols(df: pd.DataFrame, a: str, b: str, n_boot: int = 4000, seed: int = 1) -> dict:
    """Mean of a - b over windows, 90% bootstrap interval over windows, wins and losses."""
    if a not in df or b not in df:
        return {"n": 0}
    d = (df[a] - df[b]).dropna().to_numpy()
    if not len(d):
        return {"n": 0}
    boot = np.random.default_rng(seed).choice(d, (n_boot, len(d)), replace=True).mean(axis=1)
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
            "wins": int((d > 1e-12).sum()), "losses": int((d < -1e-12).sum())}


# =========================================================================== live (sealed) forecasts with v2
def live_forecast_v2(p: F.Panel, past: pd.DataFrame, future: pd.DataFrame, anchor_days: int, min_cov: float,
                     alpha: float, dist: pd.DataFrame | None, near_km: float) -> pd.DataFrame:
    """As forecast.live_forecast, with RADAR v2 (cutoff = the day after the data end, anchor fallback on)."""
    out = []
    for _, t in future.iterrows():
        L = int(t["lead"])
        one = t.to_frame().T.astype({c: "datetime64[ns]" for c in ("start", "end", "a_start", "a_end", "a2_start", "a2_end")})
        te = examples_v2(p, one, L, anchor_days, min_cov, True, dist, near_km)
        if te.empty:
            continue
        tr = examples_v2(p, past, L, anchor_days, min_cov, True, dist, near_km)
        tr = tr[tr["end"] < te["cutoff"].iloc[0]] if len(tr) else tr
        preds = predict_all_v2(tr, te, alpha)
        n_rows = int(tr.dropna(subset=["y"]).shape[0]) if len(tr) else 0
        out.append(pd.DataFrame({"target": t["target"], "key": t["key"], "kind": t["kind"], "start": t["start"].date(),
                                 "end": t["end"].date(), "lead": L, "barri": te["barri"].to_numpy(),
                                 "host": te["host"].to_numpy(), "has_last_year": te["ly"].notna().to_numpy(),
                                 "anchor_log": te["anchor_log"].to_numpy(), "year_log": te["year_log"].to_numpy(),
                                 "radar": preds[V2], "b2": preds["B2 own last year"],
                                 "model_used": "RADAR v2" if n_rows >= 200 else "B2 (too little training at this lead)"}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def load_config(root: Path) -> tuple[dict, dict, bytes]:
    raw = (root / "config" / "forecast_v2_config.json").read_bytes()
    v2 = json.loads(raw)
    base = json.loads((root / "config" / v2["base_config"]).read_text(encoding="utf-8"))
    return v2, base, raw
