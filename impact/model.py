"""RADAR-BCN | Impact on residents: do visitor peaks bring more citizen complaints (IRIS)?

Complaint uplift of barri j in window W (config/impact_config.json):
    u(j, W) = log((requests/day in W + k) / (requests/day in the baseline_days before W + k))
Requests are IRIS citizen requests with a location, in a category (cleaning, noise, civic, or their union
'tourism_sensitive'). Visitor side: the rise vs the barri's average day, actual (backtest) or sealed forecast.
Only ratios and correlations leave this module.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def categorise(iris: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adds one boolean column per category (+ tourism_sensitive, all). Returns (iris, mapping of AREA -> categories)."""
    iris = iris.copy()
    elem = iris["element"].fillna("").astype(str) if "element" in iris else ""
    text = (iris["area"].fillna("").astype(str) + " | " + elem + " | " + iris["type"].fillna("").astype(str)).map(_norm)
    for cat, kws in cfg["categories"].items():
        iris[cat] = text.str.contains("|".join(_norm(k) for k in kws), regex=True)
    iris["tourism_sensitive"] = iris[list(cfg["categories"])].any(axis=1)
    iris["all"] = True
    key = ["area", "element"] if "element" in iris else ["area"]
    m = iris.groupby(key)[list(cfg["categories"])].any()
    m["requests"] = iris.groupby(key)["requests"].sum()
    return iris, m.sort_values("requests", ascending=False).reset_index()


def daily_matrix(iris: pd.DataFrame, cat: str) -> pd.DataFrame:
    """Days x barris, requests per day in the category (0 on days without any)."""
    d = iris[iris[cat]]
    days = pd.date_range(iris["day"].min(), iris["day"].max(), freq="D")
    m = d.groupby(["day", "barri"])["requests"].sum().unstack(fill_value=0)
    return m.reindex(days, fill_value=0)


def window_uplift(M: pd.DataFrame, start, end, cfg: dict) -> pd.Series:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < M.index[0] or end > M.index[-1]:
        return pd.Series(np.nan, index=M.columns)
    b0 = max(M.index[0], start - pd.Timedelta(days=cfg["baseline_days"]))
    base = M.loc[b0:start - pd.Timedelta(days=1)]
    if len(base) < 180:
        return pd.Series(np.nan, index=M.columns)
    k = cfg["pseudocount_per_day"]
    w, b = M.loc[start:end].mean(), base.mean()
    u = np.log((w + k) / (b + k))
    return u.where(b >= cfg["min_baseline_per_day"])


def _spearman(x: pd.Series, y: pd.Series) -> float:
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < 8 or d.iloc[:, 0].std() < 1e-12 or d.iloc[:, 1].std() < 1e-12:
        return np.nan
    return float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])


def pairs(alerts: pd.DataFrame, M: pd.DataFrame, dates: pd.DataFrame, cfg: dict, visitor_col: str) -> pd.DataFrame:
    """One row per (window, rated barri): visitor rise vs average day (log) and complaint uplift."""
    rows = []
    rated = alerts[alerts["level"] != "not rated"]
    for t, g in rated.groupby("target", sort=False):
        if t not in dates.index:
            continue
        u = window_uplift(M, dates.loc[t, "start"], dates.loc[t, "end"], cfg)
        x = np.log1p(g.set_index("barri")[visitor_col].astype(float) / 100)
        d = pd.DataFrame({"x": x, "u": u.reindex(x.index)}).dropna()
        d["target"] = t
        rows.append(d.rename_axis("barri").reset_index())
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["barri", "x", "u", "target"])


def per_window_spearman(p: pd.DataFrame) -> pd.Series:
    return p.groupby("target").apply(lambda g: _spearman(g["x"], g["u"])).dropna()


def boot_mean(v: pd.Series, n: int = 4000, seed: int = 7) -> list:
    v = v.dropna().to_numpy()
    if len(v) < 3:
        return [np.nan, np.nan]
    b = np.random.default_rng(seed).choice(v, (n, len(v)), replace=True).mean(axis=1)
    return [float(np.quantile(b, .05)), float(np.quantile(b, .95))]


def elasticity(p: pd.DataFrame, n: int = 2000, seed: int = 11) -> dict:
    """Slope of complaint uplift on log visitor ratio with one intercept per window; bootstrap over windows."""
    def slope(d):
        xd = d["x"] - d.groupby("target")["x"].transform("mean")
        yd = d["u"] - d.groupby("target")["u"].transform("mean")
        den = float((xd * xd).sum())
        return float((xd * yd).sum() / den) if den > 0 else np.nan
    if p.empty:
        return {"slope": np.nan, "ci90": [np.nan, np.nan], "n": 0, "windows": 0, "plus10_pct": np.nan,
                "plus10_ci90": [np.nan, np.nan]}
    s = slope(p)
    ts = p["target"].unique()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        pick = rng.choice(ts, len(ts), replace=True)
        d = pd.concat([p[p["target"] == t].assign(target=f"{t}#{i}") for i, t in enumerate(pick)])
        bs.append(slope(d))
    bs = np.array([b for b in bs if np.isfinite(b)])
    ci = [float(np.quantile(bs, .05)), float(np.quantile(bs, .95))] if len(bs) else [np.nan, np.nan]
    # +10% visitors vs average day -> % change in complaints
    per10 = lambda b: (np.exp(b * np.log(1.10)) - 1) * 100
    return {"slope": s, "ci90": ci, "n": int(len(p)), "windows": int(len(ts)),
            "plus10_pct": float(per10(s)), "plus10_ci90": [float(per10(ci[0])), float(per10(ci[1]))]}
