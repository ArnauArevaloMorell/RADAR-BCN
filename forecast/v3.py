"""RADAR-BCN | Model v3: a weekly, probabilistic crowd forecast (rules: config/forecast_v3_config.json).

v3 = v2 (forecast/v2.py) plus
  ly_nb    inverse-distance weighted last-year pattern of the neighbouring barris (centroids within neighbour_km)
  ly_intl  the barri's last-year pattern measured on international visitors only
and a probability for every forecast: P(barri >= hotspot_pct above its average day), from the model's out-of-fold
errors on the training windows only (grouped k-fold by window, by window kind). Like a weather forecast: '70% chance'.

Evaluated on every week of 2024-2025 (never scored before by any model) and on the critical windows (secondary).
Only log uplifts, probabilities, shares and ranks leave this module (risk R10).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecast import v1 as F
from forecast import v2 as F2

V3 = "RADAR v3"
MODELS_V3 = F.MODELS + (F2.V2, V3)
KINDS = ("week", "period", "event")


# =========================================================================== features
def neighbour_weights(dist: pd.DataFrame, km: float) -> pd.DataFrame:
    """Inverse-distance weights 1/(d + 0.5) for the barris whose centroid is within km (the barri itself excluded)."""
    d = dist.to_numpy(float)
    w = np.where((d > 0) & (d <= km), 1.0 / (d + 0.5), 0.0)
    return pd.DataFrame(w, index=dist.index, columns=dist.columns)


def add_v3_features(ex: pd.DataFrame, ex_intl: pd.DataFrame | None, W: pd.DataFrame) -> pd.DataFrame:
    """ly_nb (neighbours' last-year pattern) and ly_intl (international-only last-year pattern) on v2 examples."""
    ex = ex.copy()
    nb = np.full(len(ex), np.nan)
    pos = pd.Series(np.arange(len(ex)), index=ex.index)
    for _, g in ex.groupby(["target", "lead"], sort=False):
        b = g["barri"].to_numpy()
        x = g["ly_avg_rel"].to_numpy(float)
        Wg = W.reindex(index=b, columns=b).fillna(0.0).to_numpy()
        m = np.isfinite(x)
        den = Wg[:, m].sum(axis=1)
        num = Wg[:, m] @ x[m] if m.any() else np.zeros(len(b))
        nb[pos[g.index].to_numpy()] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    ex["ly_nb"] = nb
    if ex_intl is not None and len(ex_intl):
        k = ex_intl[["target", "lead", "barri", "ly_avg_rel"]].drop_duplicates(["target", "lead", "barri"]) \
            .rename(columns={"ly_avg_rel": "ly_intl"})
        n0 = len(ex)
        ex = ex.merge(k, on=["target", "lead", "barri"], how="left")
        assert len(ex) == n0
    else:
        ex["ly_intl"] = np.nan
    return ex


DIFF_FEATURES_V3 = F2.DIFF_FEATURES_V2 + ["ly_nb", "ly_intl"]


def _design_v3(df: pd.DataFrame) -> pd.DataFrame:
    X = F2._design_v2(df)
    X["ly_nb"] = df["ly_nb"].fillna(0.0).to_numpy()
    X["ly_intl"] = df["ly_intl"].fillna(df["ly_avg_rel"]).fillna(0.0).to_numpy()
    return X[DIFF_FEATURES_V3]


class RadarV3:
    """v2's two parts with the v3 features, plus an error sample per window kind from grouped out-of-fold fits."""

    def __init__(self, alpha: float = 3.0, folds: int = 5):
        self.alpha, self.folds = alpha, folds

    def _fit(self, d: pd.DataFrame):
        from sklearn.linear_model import Ridge
        X = _design_v3(d)
        mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
        m = Ridge(alpha=self.alpha).fit(((X - mu) / sd).to_numpy(), (d["y"] - d["y_city"]).to_numpy(),
                                        sample_weight=F2.critical_weights(d))
        return m, mu, sd

    def _pred(self, fit, te: pd.DataFrame) -> np.ndarray:
        m, mu, sd = fit
        return te["ly_city_v2"].fillna(0.0).to_numpy() + m.predict(((_design_v3(te) - mu) / sd).to_numpy())

    def fit(self, tr: pd.DataFrame, spread: bool = True, pct: float = 25.0):
        d = tr.dropna(subset=["y", "y_city"])
        self.full = self._fit(d)
        self.resid, self.cal, self.scale = {}, {}, {}
        if spread and self.folds >= 2 and d["target"].nunique() >= 2 * self.folds:
            order = d.drop_duplicates("target").sort_values("start")["target"].to_numpy()
            fold = pd.Series(np.arange(len(order)) % self.folds, index=order)
            f = d["target"].map(fold).to_numpy()
            oof = np.full(len(d), np.nan)
            for k in range(self.folds):
                tr_k, te_k = d[f != k], d[f == k]
                oof[f == k] = self._pred(self._fit(tr_k), te_k)
            r = d["y"].to_numpy() - oof
            for kind in KINDS:
                v = r[(d["kind"] == kind).to_numpy() & np.isfinite(r)]
                if len(v) >= 200:
                    self.resid[kind] = np.quantile(v, np.linspace(0.0025, 0.9975, 400))
            allr = r[np.isfinite(r)]
            if len(allr):
                self.resid["all"] = np.quantile(allr, np.linspace(0.0025, 0.9975, 400))
            # calibration: logistic on the out-of-fold margin over the threshold, scaled by each barri's own error spread
            ok = np.isfinite(r) & d["anchor_log"].notna().to_numpy() & d["year_log"].notna().to_numpy()
            with_ly = ok & (d["editions"].fillna(0).to_numpy() >= 1)     # like the forecasts: at least one past edition
            if with_ly.sum() >= 200:
                ok = with_ly
            v_all = float(np.nanvar(r[ok])) if ok.any() else 1.0
            st = pd.DataFrame({"b": d["barri"].to_numpy()[ok], "r": r[ok]}).groupby("b")["r"].agg(["var", "count"])
            self.scale = np.sqrt((st["var"].fillna(v_all) * st["count"] + 20 * v_all) / (st["count"] + 20)).to_dict()
            self.scale_all = np.sqrt(v_all)
            z = self._z(d.iloc[np.flatnonzero(ok)], oof[ok], pct)
            o = (d["y"].to_numpy()[ok] + d["anchor_log"].to_numpy()[ok] - d["year_log"].to_numpy()[ok]) >= np.log1p(pct / 100)
            kd = d["kind"].to_numpy()[ok]
            from sklearn.linear_model import LogisticRegression
            for kind in KINDS + ("all",):
                m = np.ones(len(z), bool) if kind == "all" else kd == kind
                if m.sum() >= 200 and 0 < o[m].mean() < 1:
                    lr = LogisticRegression(C=100.0).fit(z[m][:, None], o[m])
                    self.cal[kind] = (float(lr.intercept_[0]), float(lr.coef_[0, 0]))
        return self

    def _z(self, te: pd.DataFrame, pred: np.ndarray, pct: float) -> np.ndarray:
        margin = te["anchor_log"].to_numpy() + pred - te["year_log"].to_numpy() - np.log1p(pct / 100)
        s = te["barri"].map(self.scale).fillna(getattr(self, "scale_all", 1.0)).to_numpy(float)
        return margin / np.maximum(s, 1e-6)

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        return self._pred(self.full, te)

    def prob_above(self, te: pd.DataFrame, pred: np.ndarray, pct: float) -> np.ndarray:
        """P(window level >= (1 + pct/100) x the barri's average day) for each row: calibrated logistic on the margin
        over the threshold in units of the barri's own error spread (falls back to the raw error sample)."""
        if self.cal:
            z = self._z(te, pred, pct)
            kinds = te["kind"].to_numpy()
            out = np.full(len(te), np.nan)
            for kind in np.unique(kinds):
                a, b = self.cal.get(kind, self.cal.get("all"))
                m = kinds == kind
                out[m] = 1 / (1 + np.exp(-(a + b * z[m])))
            return np.where(np.isfinite(z), out, np.nan)
        out = np.full(len(te), np.nan)
        gap = np.log1p(pct / 100) - (te["anchor_log"].to_numpy() + pred - te["year_log"].to_numpy())
        kinds = te["kind"].to_numpy()
        for kind in np.unique(kinds):
            r = self.resid.get(kind, self.resid.get("all"))
            if r is None:
                continue
            m = kinds == kind
            out[m] = (r[None, :] > gap[m][:, None]).mean(axis=1)
        return np.where(np.isfinite(gap), out, np.nan)

    def coefficients(self) -> pd.Series:
        return pd.Series(self.full[0].coef_, index=DIFF_FEATURES_V3)


def hot(df: pd.DataFrame, pct: float, col: str = "y") -> pd.Series:
    """Did (or will, for col = a forecast) the barri end >= pct above its average day?"""
    v = df[col] + df["anchor_log"] - df["year_log"]
    return (v >= np.log1p(pct / 100)).where(v.notna())


def climatology(train: pd.DataFrame, barris, pct: float, around=None, days: int = 21) -> pd.Series:
    """(hotspot weeks + 1) / (weeks + 2) per barri over the training weeks (all ended before the cutoff).
    around = a date: SEASONAL climatology, only the earlier weeks starting within +-days of the same calendar date."""
    w = train[(train["kind"] == "week")].dropna(subset=["y", "anchor_log", "year_log"])
    if around is not None and len(w):
        doy = pd.Timestamp(around).dayofyear
        dd = (w["start"].dt.dayofyear - doy).abs()
        w = w[np.minimum(dd, 365 - dd) <= days]
    h = hot(w, pct)
    g = pd.DataFrame({"barri": w["barri"], "h": h.astype(float)}).groupby("barri")["h"].agg(["sum", "count"])
    c = (g["sum"] + 1) / (g["count"] + 2)
    return c.reindex(barris).fillna(0.5)


# =========================================================================== backtest
def backtest_v3(ex: pd.DataFrame, eval_years, alpha: float, kinds, pct: float, folds: int) -> pd.DataFrame:
    """Rolling origin as forecast.backtest; every evaluated window gets B0-B2, v1, v2, v3, P_v3 and climatology."""
    ev = ex[ex["kind"].isin(kinds) & ex["year"].isin(eval_years) & ex["y"].notna()]
    res = []
    for (tgt, lead), te in ev.groupby(["target", "lead"], sort=False):
        cutoff = te["cutoff"].iloc[0]
        tr = ex[(ex["lead"] == lead) & (ex["end"] < cutoff)]
        ok = tr.dropna(subset=["y"])
        preds = F2.predict_all_v2(tr, te, alpha)
        if len(ok) >= 200:
            m3 = RadarV3(alpha, folds).fit(ok, pct=pct)
            p3 = m3.predict(te)
            prob = m3.prob_above(te, p3, pct)
        else:
            p3, prob = preds["B2 own last year"], np.full(len(te), np.nan)
        preds[V3] = p3
        r = te[["target", "key", "kind", "year", "lead", "barri", "y", "y_city", "host", "anchor_log", "year_log"]].copy()
        r["n_train_windows"] = tr["target"].nunique()
        for m, v in preds.items():
            r[m] = v
        r["p_v3"] = prob
        r["p_clim"] = climatology(ok, te["barri"].to_numpy(), pct, around=te["start"].iloc[0]).to_numpy()
        r["p_clim_flat"] = climatology(ok, te["barri"].to_numpy(), pct).to_numpy()
        r["hot"] = hot(r, pct)
        res.append(r)
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


def brier(bt: pd.DataFrame, rated, lead: int, n_boot: int = 4000, seed: int = 2) -> dict:
    """Brier score of P_v3 and of climatology per window; skill = 1 - sum BS_v3 / sum BS_clim, interval over windows."""
    b = bt[(bt["lead"] == lead) & bt["barri"].isin(set(rated))].dropna(subset=["p_v3", "p_clim", "hot"])
    if b.empty:
        return {"n": 0}
    o = b["hot"].astype(float)
    per = pd.DataFrame({"target": b["target"], "v3": (b["p_v3"] - o) ** 2, "clim": (b["p_clim"] - o) ** 2}) \
        .groupby("target")[["v3", "clim"]].mean()
    v, c = per["v3"].to_numpy(), per["clim"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), (n_boot, len(per)))
    boot = 1 - v[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1e-12)
    flat = float(((b["p_clim_flat"] - o) ** 2).mean()) if "p_clim_flat" in b else np.nan
    return {"n": int(len(per)), "bs_v3": float(v.mean()), "bs_clim": float(c.mean()), "skill": float(1 - v.sum() / c.sum()),
            "bs_clim_flat": flat, "skill_vs_flat": float(1 - v.mean() / flat) if flat == flat and flat > 0 else np.nan,
            "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))], "base_rate": float(o.mean()),
            "wins": int((v < c).sum()), "losses": int((v > c).sum())}


def reliability(bt: pd.DataFrame, rated, lead: int, bins=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001)) -> pd.DataFrame:
    b = bt[(bt["lead"] == lead) & bt["barri"].isin(set(rated))].dropna(subset=["p_v3", "hot"])
    cut = pd.cut(b["p_v3"], bins, right=False)
    t = b.assign(bin=cut, o=b["hot"].astype(float)).groupby("bin", observed=True).agg(
        forecasts=("o", "size"), mean_p=("p_v3", "mean"), observed=("o", "mean")).reset_index()
    t["bin"] = t["bin"].astype(str)
    return t


# =========================================================================== live weeks
def future_weeks(last_day, n: int) -> pd.DataFrame:
    first = pd.Timestamp(last_day) + pd.Timedelta(days=1)
    first = first + pd.Timedelta(days=(7 - first.dayofweek) % 7)
    starts = pd.date_range(first, periods=n, freq="7D")
    w = pd.DataFrame({"start": starts, "end": starts + pd.Timedelta(days=6)})
    w["key"], w["kind"], w["scope"] = "week", "week", "city"
    w["year"] = w["start"].dt.year
    w["target"] = "week_" + w["start"].dt.strftime("%Y-%m-%d")
    w["a_start"], w["a_end"] = w["start"] - pd.Timedelta(days=364), w["end"] - pd.Timedelta(days=364)
    w["a2_start"], w["a2_end"] = w["start"] - pd.Timedelta(days=728), w["end"] - pd.Timedelta(days=728)
    w["lead"] = (w["start"] - (pd.Timestamp(last_day) + pd.Timedelta(days=1))).dt.days
    return w


def live_v3(p, p_intl, past: pd.DataFrame, future: pd.DataFrame, cfg: dict, v2: dict, v3: dict, dist, W) -> pd.DataFrame:
    """Every future target (weeks and critical windows) at its own lead, cutoff = the day after the data end."""
    out = []
    a, mc = cfg["anchor_days"], cfg["min_window_coverage"]
    cache = {}
    for _, t in future.iterrows():
        L = int(t["lead"])
        one = t.to_frame().T.astype({c: "datetime64[ns]" for c in ("start", "end", "a_start", "a_end", "a2_start", "a2_end")})
        te = F2.examples_v2(p, one, L, a, mc, True, dist, v2["near_event_km"])
        if te.empty:
            continue
        te_i = F2.examples_v2(p_intl, one, L, a, mc, True, dist, v2["near_event_km"]) if p_intl is not None else None
        te = add_v3_features(te, te_i, W)
        if L not in cache:
            tr = F2.examples_v2(p, past, L, a, mc, True, dist, v2["near_event_km"])
            tr_i = F2.examples_v2(p_intl, past, L, a, mc, True, dist, v2["near_event_km"]) if p_intl is not None else None
            cache[L] = add_v3_features(tr, tr_i, W)
        tr = cache[L]
        tr = tr[tr["end"] < te["cutoff"].iloc[0]].dropna(subset=["y"])
        if len(tr) < 200:
            continue
        m3 = RadarV3(cfg["ridge_alpha"], v3["oof_folds"]).fit(tr, pct=v3["hotspot_pct"])
        pr = m3.predict(te)
        out.append(pd.DataFrame({
            "target": t["target"], "key": t["key"], "kind": t["kind"], "start": pd.Timestamp(t["start"]).date(),
            "end": pd.Timestamp(t["end"]).date(), "lead": L, "barri": te["barri"].to_numpy(),
            "host": te["host"].to_numpy(), "anchor_log": te["anchor_log"].to_numpy(), "year_log": te["year_log"].to_numpy(),
            "radar": pr, "b2": te["ly"].fillna(te["ly_city"]).fillna(0.0).to_numpy(), "has_last_year": te["ly"].notna().to_numpy(),
            "p_hotspot": m3.prob_above(te, pr, v3["hotspot_pct"]),
            "p_climatology": climatology(tr, te["barri"].to_numpy(), v3["hotspot_pct"], around=pd.Timestamp(t["start"])).to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
