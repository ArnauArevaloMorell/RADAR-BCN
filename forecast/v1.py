"""RADAR-BCN | Forecast each barri's tourist pressure in an upcoming critical window, weeks ahead.

Question: standing at a cutoff date (7, 14 or 28 days before Easter, summer, Christmas or an event), which barris
will rise most above their current level during the window, and by how much?

  level(j, W)   mean log visitors per resident of barri j over the days of window W
  anchor(j, c)  weekday-matched mean log visitors per resident of j over the ordinary days in the `anchor_days`
                before cutoff c (same-year data: where the barri stands now)
  y(j, W)       level(j, W) - anchor(j, c)            the window's uplift over the barri's current level (target)

Features, all known at the cutoff:
  ly            y of the same window LAST year (same key, so Easter is matched to Easter even when it moves),
                computed with the same lead time: the barri's own seasonal shape
  ly_city       the same for the whole city
  trend_rel     anchor this year minus anchor at last year's analogue cutoff, minus the city's: recent momentum
  intl_share    international share of the barri's visitors in the anchor days
  weekend       weekend minus weekday log pressure over the 8 weeks before the cutoff (leisure profile)
  host          1 if the event in W is held in the barri (calendar scope)
  log_pop       residents (log)

Training rows are every window whose last day is before the cutoff: the critical windows already past and every
ordinary week (Monday to Sunday) with its analogue 364 days earlier. Evaluation is on the critical windows only.

Models: B0 no change (y = 0) · B1 the city's own last-year uplift for every barri · B2 each barri's own last-year
uplift (seasonal naive) · RADAR = city part (B1) + barri part (ridge regression of the uplift beyond the city on the
features above, expressed relative to the city or to the other barris). Nothing here outputs visitor counts: only
log uplifts, percentages and ranks (risk R10).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MODELS = ("B0 no change", "B1 city last year", "B2 own last year", "RADAR")
FALLBACK_DAYS = 120         # sealed forecasts: how far back to look for the barri's latest ordinary days


# =========================================================================== panels
@dataclass
class Panel:
    days: pd.DatetimeIndex
    barris: list
    L: np.ndarray            # days x barris, log visitors per resident (NaN when missing or 0)
    Lc: np.ndarray           # days, city log visitors per resident
    intl: np.ndarray         # days x barris, international share
    weekday: np.ndarray      # days
    ordinary: np.ndarray     # days, bool
    pop: pd.Series           # barri -> residents (latest year)

    def idx(self, d) -> int:
        return int((pd.Timestamp(d) - self.days[0]).days)


def make_panel(b: pd.DataFrame, c: Optional[pd.DataFrame], cat: pd.DataFrame, pop: pd.DataFrame) -> Panel:
    days = pd.date_range(b["day"].min(), b["day"].max(), freq="D")
    piv = b.pivot_table(index="day", columns="barrio", values="pressure").reindex(days)
    barris = list(piv.columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(piv.where(piv > 0).to_numpy(dtype=float))
        if c is not None:
            cs = c.set_index("day")["pressure"].reindex(days)
            Lc = np.log(cs.where(cs > 0).to_numpy(dtype=float))
        else:   # no city table: median barri as the city benchmark
            Lc = np.nanmedian(L, axis=1)
    intl = b.pivot_table(index="day", columns="barrio", values="intl_share").reindex(index=days, columns=barris).to_numpy(float)
    cc = cat.set_index("day").reindex(days)
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    return Panel(days, barris, L, Lc, intl, days.dayofweek.to_numpy(), cc["ordinary"].fillna(False).to_numpy(bool),
                 latest.reindex(barris))


# =========================================================================== levels
def _weekday_counts(p: Panel, start, end) -> np.ndarray:
    wd = pd.date_range(start, end, freq="D").dayofweek
    return np.bincount(wd, minlength=7).astype(float)


def window_level(p: Panel, start, end, min_cov: float) -> tuple[np.ndarray, float]:
    """(barri log level, city log level) over the window days; NaN when fewer than min_cov of the days exist."""
    i0, i1 = p.idx(start), p.idx(end)
    if i0 < 0 or i1 >= len(p.days):
        return np.full(len(p.barris), np.nan), np.nan
    blk, cblk = p.L[i0:i1 + 1], p.Lc[i0:i1 + 1]
    n = i1 - i0 + 1
    cov = np.sum(~np.isnan(blk), axis=0) / n
    with np.errstate(all="ignore"):
        lv = np.where(cov >= min_cov, np.nanmean(blk, axis=0), np.nan)
        lc = np.nanmean(cblk) if np.sum(~np.isnan(cblk)) / n >= min_cov else np.nan
    return lv, lc


def anchor_level(p: Panel, cutoff, anchor_days: int, wcounts: np.ndarray, fallback: bool = False) -> tuple[np.ndarray, float]:
    """Weekday-matched mean over the ordinary days in [cutoff - anchor_days, cutoff - 1]: (barri, city).
    fallback=True: when fewer than 7 of those days are ordinary (the cutoff sits inside a period, e.g. at the end of
    August), use the last `anchor_days` ordinary days within the FALLBACK_DAYS before the cutoff instead: the barri's
    latest normal level. Used by the sealed forecasts and their accuracy check, never by the pre-registered backtest."""
    i1 = p.idx(cutoff) - 1
    i0 = i1 - anchor_days + 1
    if i0 < 0 or i1 >= len(p.days):
        return np.full(len(p.barris), np.nan), np.nan
    sel = np.arange(i0, i1 + 1)
    if fallback and p.ordinary[sel].sum() < 7:
        far = np.arange(max(0, i1 - FALLBACK_DAYS + 1), i1 + 1)
        sel = far[p.ordinary[far]][-anchor_days:]
    else:
        sel = sel[p.ordinary[sel]]
    if len(sel) < 7:
        return np.full(len(p.barris), np.nan), np.nan
    wd = p.weekday[sel]
    w = wcounts / wcounts.sum()

    def wmean(x):             # x: len(sel) x k
        x = x.reshape(len(sel), -1)
        with np.errstate(all="ignore"):
            overall = np.nanmean(x, axis=0)
            by = np.vstack([np.nanmean(x[wd == d], axis=0) if np.any(wd == d) else np.full(x.shape[1], np.nan)
                            for d in range(7)])
        by = np.where(np.isnan(by), overall[None, :], by)
        return (w[:, None] * by).sum(axis=0)

    return wmean(p.L[sel]), float(wmean(p.Lc[sel])[0])


def year_level(p: Panel, cutoff, days: int = 365, min_days: int = 60) -> np.ndarray:
    """The barri's AVERAGE DAY: mean log visitors per resident over the ordinary days in the year before the cutoff
    (all days if fewer than min_days are ordinary). Known at the cutoff. Used to read a forecast as 'X% above the
    barri's average day', the number a manager asks for; it never enters the model."""
    i1 = p.idx(cutoff) - 1
    if i1 < 0:
        return np.full(len(p.barris), np.nan)
    sel = np.arange(max(0, i1 - days + 1), min(i1, len(p.days) - 1) + 1)
    o = sel[p.ordinary[sel]]
    sel = o if len(o) >= min_days else sel
    if len(sel) < min_days:
        return np.full(len(p.barris), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(p.L[sel], axis=0)


def _recent(p: Panel, cutoff, days: int):
    i1 = p.idx(cutoff) - 1
    i0 = max(0, i1 - days + 1)
    return np.arange(i0, i1 + 1) if i1 >= 0 else np.arange(0)


# =========================================================================== targets and examples
def targets(wins: pd.DataFrame, first_day, last_day, weeks: bool = True) -> pd.DataFrame:
    """Critical windows (periods, events) with their last-year analogue, plus every Monday-Sunday week."""
    w = wins[["key", "kind", "year", "start", "end", "scope"]].copy()
    w = w[(w["start"] >= pd.Timestamp(first_day)) & (w["end"] <= pd.Timestamp(last_day))]
    w["target"] = w["key"] + "_" + w["year"].astype(str)
    w = w.drop_duplicates("target")
    prev = w.set_index(["key", "year"])[["start", "end"]]
    a = [prev.loc[(k, y - 1)] if (k, y - 1) in prev.index else None for k, y in zip(w["key"], w["year"])]
    w["a_start"] = [x["start"] if x is not None else pd.NaT for x in a]
    w["a_end"] = [x["end"] if x is not None else pd.NaT for x in a]
    out = [w]
    if weeks:
        mondays = pd.date_range(pd.Timestamp(first_day), pd.Timestamp(last_day) - pd.Timedelta(days=6), freq="W-MON")
        wk = pd.DataFrame({"start": mondays, "end": mondays + pd.Timedelta(days=6)})
        wk["key"], wk["kind"], wk["scope"] = "week", "week", "city"
        wk["year"] = wk["start"].dt.year
        wk["target"] = "week_" + wk["start"].dt.strftime("%Y-%m-%d")
        wk["a_start"], wk["a_end"] = wk["start"] - pd.Timedelta(days=364), wk["end"] - pd.Timedelta(days=364)
        out.append(wk)
    t = pd.concat(out, ignore_index=True)
    t["kind"] = t["kind"].replace({"period": "period", "event": "event"})
    return t.reset_index(drop=True)


def examples(p: Panel, tg: pd.DataFrame, lead: int, anchor_days: int = 28, min_cov: float = 0.8,
             fallback: bool = False) -> pd.DataFrame:
    """One row per (target, barri) with the target y and the features known at cutoff = start - lead."""
    rows = []
    logpop = np.log(p.pop.to_numpy(float))
    for _, t in tg.iterrows():
        cutoff = t["start"] - pd.Timedelta(days=lead)
        wc = _weekday_counts(p, t["start"], t["end"])
        anc, anc_c = anchor_level(p, cutoff, anchor_days, wc, fallback)
        if np.all(np.isnan(anc)):
            continue
        lv, lc = window_level(p, t["start"], t["end"], min_cov)
        y, y_c = lv - anc, lc - anc_c
        ly = np.full(len(p.barris), np.nan); ly_c = np.nan
        tr = np.full(len(p.barris), np.nan); tr_c = np.nan
        if pd.notna(t["a_start"]):
            a_cut = t["a_start"] - pd.Timedelta(days=lead)
            a_anc, a_anc_c = anchor_level(p, a_cut, anchor_days, wc, fallback)
            a_lv, a_lc = window_level(p, t["a_start"], t["a_end"], min_cov)
            ly, ly_c = a_lv - a_anc, a_lc - a_anc_c
            tr, tr_c = anc - a_anc, anc_c - a_anc_c
        sel = _recent(p, cutoff, anchor_days)
        sel_o = sel[p.ordinary[sel]] if len(sel) else sel
        with np.errstate(all="ignore"):
            intl = np.nanmean(p.intl[sel_o], axis=0) if len(sel_o) else np.full(len(p.barris), np.nan)
            s8 = _recent(p, cutoff, 56)
            we = p.weekday[s8] >= 5
            weekend = np.nanmean(p.L[s8][we], axis=0) - np.nanmean(p.L[s8][~we], axis=0) if len(s8) else np.nan
        rows.append(pd.DataFrame({
            "target": t["target"], "key": t["key"], "kind": t["kind"], "year": int(t["year"]), "lead": lead,
            "start": t["start"], "end": t["end"], "cutoff": cutoff, "barri": p.barris,
            "y": y, "y_city": y_c, "anchor_log": anc, "year_log": year_level(p, cutoff), "ly": ly, "ly_city": ly_c, "trend_rel": tr - tr_c, "trend_city": tr_c,
            "intl_share": intl, "weekend": weekend, "host": (np.array(p.barris) == str(t["scope"])).astype(float),
            "log_pop": logpop, "log_days": np.log((t["end"] - t["start"]).days + 1)}))
    ex = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(ex):
        ex["ly_missing"] = ex["ly"].isna().astype(float)
        for k in ("week", "period", "event"):
            ex[f"is_{k}"] = (ex["kind"] == k).astype(float)
    return ex


# =========================================================================== models
DIFF_FEATURES = ["ly_rel", "ly_rel_period", "ly_rel_event", "ly_missing", "trend_rel", "intl_c", "weekend_c",
                 "host", "host_event", "log_pop"]


def _design(df: pd.DataFrame) -> pd.DataFrame:
    """Features of the barri part: everything relative to the city or to the other barris in the same window."""
    X = pd.DataFrame(index=df.index)
    ly_rel = (df["ly"] - df["ly_city"]).fillna(0.0)
    X["ly_rel"] = ly_rel
    X["ly_rel_period"] = ly_rel * df["is_period"]
    X["ly_rel_event"] = ly_rel * df["is_event"]
    X["ly_missing"] = df["ly_missing"]
    X["trend_rel"] = df["trend_rel"].fillna(0.0)
    g = df.groupby(["target", "lead"])
    X["intl_c"] = (df["intl_share"] - g["intl_share"].transform("mean")).fillna(0.0)
    X["weekend_c"] = (df["weekend"] - g["weekend"].transform("mean")).fillna(0.0)
    X["host"] = df["host"]
    X["host_event"] = df["host"] * df["is_event"]
    X["log_pop"] = (df["log_pop"] - df["log_pop"].mean()).fillna(0.0)
    return X[DIFF_FEATURES]


class Radar:
    """Two parts. City: the city's own uplift in the same window last year (0 if none). Barri: ridge regression of
    the barri's uplift beyond the city (y - y_city) on features known at the cutoff. Prediction = city + barri.
    Only the barri part decides the ranking."""

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def fit(self, tr: pd.DataFrame):
        from sklearn.linear_model import Ridge
        d = tr.dropna(subset=["y", "y_city"])
        X = _design(d)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1).fillna(1)
        self.m = Ridge(alpha=self.alpha).fit(((X - self.mu) / self.sd).to_numpy(), (d["y"] - d["y_city"]).to_numpy())
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        X = _design(te)
        return te["ly_city"].fillna(0.0).to_numpy() + self.m.predict(((X - self.mu) / self.sd).to_numpy())

    def coefficients(self) -> pd.Series:
        return pd.Series(self.m.coef_, index=DIFF_FEATURES)


def predict_all(train: pd.DataFrame, test: pd.DataFrame, alpha: float) -> dict:
    out = {"B0 no change": np.zeros(len(test)),
           "B1 city last year": test["ly_city"].fillna(0.0).to_numpy(),
           "B2 own last year": test["ly"].fillna(test["ly_city"]).fillna(0.0).to_numpy()}
    ok = train.dropna(subset=["y"])
    out["RADAR"] = Radar(alpha).fit(ok).predict(test) if len(ok) >= 200 else out["B2 own last year"]
    return out


# =========================================================================== backtest
def backtest(ex: pd.DataFrame, eval_years, alpha: float = 3.0, eval_kinds=("period", "event")) -> pd.DataFrame:
    """Rolling origin: each evaluation target is predicted by models fitted only on windows that ENDED before
    its cutoff. Returns one row per (target, barri) with the actual y and every model's prediction."""
    ev = ex[ex["kind"].isin(eval_kinds) & ex["year"].isin(eval_years) & ex["y"].notna()]
    res = []
    for (tgt, lead), te in ev.groupby(["target", "lead"], sort=False):
        cutoff = te["cutoff"].iloc[0]
        tr = ex[(ex["lead"] == lead) & (ex["end"] < cutoff)]
        preds = predict_all(tr, te, alpha)
        r = te[["target", "key", "kind", "year", "lead", "barri", "y", "y_city", "host", "anchor_log", "year_log"]].copy()
        r["n_train_windows"] = tr["target"].nunique()
        for m, v in preds.items():
            r[m] = v
        res.append(r)
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


def score(bt: pd.DataFrame, eligible, k: int = 10, models=MODELS) -> pd.DataFrame:
    """Per (target, lead, model): Spearman across eligible barris (who rises most), MAE of the log uplift, and
    precision of the top-k predicted risers. A prediction that is the same for every barri has no ranking: 0."""
    rows = []
    for (tgt, lead), g in bt[bt["barri"].isin(eligible)].dropna(subset=["y"]).groupby(["target", "lead"], sort=False):
        top_true = set(g.nlargest(k, "y")["barri"])
        for m in models:
            pr = g[m].to_numpy()
            const = np.nanstd(pr) < 1e-12
            rho = 0.0 if const else float(spearmanr(pr, g["y"], nan_policy="omit")[0])
            prec = np.nan if const else len(top_true & set(g.assign(_p=pr).nlargest(k, "_p")["barri"])) / k
            rows.append({"target": tgt, "key": g["key"].iloc[0], "kind": g["kind"].iloc[0], "year": int(g["year"].iloc[0]),
                         "lead": lead, "model": m, "spearman": rho, "mae": float(np.nanmean(np.abs(pr - g["y"]))),
                         "top_k_precision": prec, "chance": k / len(g), "n_barris": len(g),
                         "n_train_windows": int(g["n_train_windows"].iloc[0])})
    return pd.DataFrame(rows)


def summary(sc: pd.DataFrame) -> pd.DataFrame:
    return (sc.groupby(["lead", "model"])
              .agg(windows=("target", "nunique"), spearman=("spearman", "mean"), mae=("mae", "mean"),
                   top_k_precision=("top_k_precision", "mean"), chance=("chance", "mean"))
              .reset_index())


def paired(sc: pd.DataFrame, a: str, b: str, lead: int, n_boot: int = 4000, seed: int = 1) -> dict:
    """Mean Spearman difference a - b over windows at one lead, with a bootstrap 90% interval and the win count."""
    s = sc[sc["lead"] == lead].pivot_table(index="target", columns="model", values="spearman")
    if a not in s or b not in s or s.empty:
        return {"n": 0}
    d = (s[a] - s[b]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (n_boot, len(d)), replace=True).mean(axis=1) if len(d) else np.array([np.nan])
    return {"n": int(len(d)), "mean_diff": float(d.mean()) if len(d) else np.nan,
            "ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


# =========================================================================== live (sealed) forecasts
def live_targets(wins: pd.DataFrame, last_day, horizon_end) -> pd.DataFrame:
    """Critical windows that start after the data end and finish by horizon_end, with their last-year analogue."""
    w = wins[["key", "kind", "year", "start", "end", "scope"] + (["check"] if "check" in wins else [])].copy()
    prev = w.set_index(["key", "year"])[["start", "end"]]
    prev = prev[~prev.index.duplicated()]
    f = w[(w["start"] > pd.Timestamp(last_day)) & (w["end"] <= pd.Timestamp(horizon_end))].copy()
    f["target"] = f["key"] + "_" + f["year"].astype(str)
    a = [prev.loc[(k, y - 1)] if (k, y - 1) in prev.index else None for k, y in zip(f["key"], f["year"])]
    f["a_start"] = [x["start"] if x is not None else pd.NaT for x in a]
    f["a_end"] = [x["end"] if x is not None else pd.NaT for x in a]
    f["lead"] = (f["start"] - (pd.Timestamp(last_day) + pd.Timedelta(days=1))).dt.days
    return f.drop_duplicates("target").sort_values("start").reset_index(drop=True)


def live_forecast(p: Panel, past: pd.DataFrame, future: pd.DataFrame, anchor_days: int = 28, min_cov: float = 0.8,
                  alpha: float = 3.0) -> pd.DataFrame:
    """Forecast every future window at its own lead (cutoff = the day after the data end), with RADAR trained on
    every past window at that same lead. `past` = targets() over the data range (critical windows and weeks)."""
    out = []
    for _, t in future.iterrows():
        L = int(t["lead"])
        te = examples(p, t.to_frame().T.astype({"start": "datetime64[ns]", "end": "datetime64[ns]",
                                                  "a_start": "datetime64[ns]", "a_end": "datetime64[ns]"}),
                      L, anchor_days, min_cov, fallback=True)
        if te.empty:
            continue
        tr = examples(p, past, L, anchor_days, min_cov, fallback=True)
        tr = tr[tr["end"] < te["cutoff"].iloc[0]] if len(tr) else tr
        preds = predict_all(tr, te, alpha) if len(tr) else {"RADAR": te["ly"].fillna(te["ly_city"]).fillna(0.0).to_numpy(),
                                                            "B2 own last year": te["ly"].fillna(te["ly_city"]).fillna(0.0).to_numpy()}
        n_rows = int(tr.dropna(subset=["y"]).shape[0]) if len(tr) else 0
        out.append(pd.DataFrame({"target": t["target"], "key": t["key"], "kind": t["kind"], "start": t["start"].date(),
                                 "end": t["end"].date(), "lead": L, "barri": te["barri"].to_numpy(),
                                 "host": te["host"].to_numpy(), "has_last_year": te["ly"].notna().to_numpy(),
                                 "anchor_log": te["anchor_log"].to_numpy(), "year_log": te["year_log"].to_numpy(),
                                 "radar": preds["RADAR"], "b2": preds["B2 own last year"],
                                 "model_used": "RADAR" if n_rows >= 200 else "B2 (too little training at this lead)"}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# =========================================================================== data quality
def quality_flags(p: Panel, max_ratio: float = 2.0) -> pd.DataFrame:
    """Barris whose level relative to the city changes by more than `max_ratio` (either way) between the same month
    of consecutive years. Tourism shifts a barri's share of the city gradually; a doubling or halving in a month is
    almost always a break in the data (antenna or assignment change), and it would dominate any forecast built on
    last year's pattern. Returns one row per flagged barri: months flagged, the largest change and when.
    Ratios only, no counts."""
    rel = pd.DataFrame(p.L - p.Lc[:, None], index=p.days, columns=p.barris)
    m = rel.groupby([rel.index.year, rel.index.month]).median()
    m.index.names = ["year", "month"]
    full = rel.groupby([rel.index.year, rel.index.month]).size()
    m = m[full.reindex(m.index).to_numpy() >= 20]                       # months with at least 20 days of data
    rows = []
    for (y, mo) in m.index:
        if (y - 1, mo) not in m.index:
            continue
        d = m.loc[(y, mo)] - m.loc[(y - 1, mo)]
        for b, v in d[np.abs(d) > np.log(max_ratio)].items():
            rows.append({"barri": b, "month": f"{y}-{mo:02d}", "change_vs_city_pct": (np.exp(v) - 1) * 100})
    if not rows:
        return pd.DataFrame(columns=["barri", "months_flagged", "first_month", "last_month", "largest_change_pct"])
    r = pd.DataFrame(rows)
    r["abs"] = r["change_vs_city_pct"].abs()
    out = (r.sort_values("month").groupby("barri")
             .agg(months_flagged=("month", "size"), first_month=("month", "first"), last_month=("month", "last"))
             .join(r.loc[r.groupby("barri")["abs"].idxmax()].set_index("barri")["change_vs_city_pct"]
                   .rename("largest_change_pct")))
    return out.reset_index().sort_values("months_flagged", ascending=False).reset_index(drop=True)
