"""RADAR-BCN | Who makes the crowd: everyone, residents, visitors from outside Barcelona, overnight tourists.

Rules in config/people_config.json. The tourism tables count only people who live outside Barcelona; residents moving
between barris come from the daily mobility tables (segment Residente). Every group is read against its OWN average
day per barri, so trips (mobility) and unique visitors (tourism) are never added together.
Only log ratios, percentages, correlations and ranks leave this module (risk R10).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from shared import periods as PR

GROUPS = ("everyone", "residents", "visitors", "tourists")
VISITOR_SEGS = ("Internacional", "Nacional", "Regional")


def trip_panels(od: pd.DataFrame, pop: pd.DataFrame) -> dict:
    """Daily OD (day, origin, dest, segment columns) -> {group: (barri panel, city panel)} of trips INTO each barri
    from the other barris, per resident of the barri (column 'pressure', as periods.daily_panel)."""
    d = od[od["origin"].astype(str) != od["dest"].astype(str)].copy()
    d["day"] = pd.to_datetime(d["day"])
    d["visitors"] = d[[c for c in VISITOR_SEGS if c in d]].sum(axis=1)
    d["residents"] = d["Residente"] if "Residente" in d else 0.0
    d["everyone"] = d["visitors"] + d["residents"]
    g = d.groupby(["day", "dest"], as_index=False)[["everyone", "residents", "visitors"]].sum().rename(columns={"dest": "barrio"})
    out = {}
    for grp in ("everyone", "residents", "visitors"):
        b = g[["day", "barrio", grp]].rename(columns={grp: "value"})
        b = b[b["value"] > 0].copy()
        if b.empty:
            continue
        b["population"] = PR.attach_population(b, pop, "barrio")
        b["pressure"] = b["value"] / b["population"]
        c = b.groupby("day", as_index=False)["value"].sum()
        c["population"] = PR.attach_population(c, pop, "city")
        c["pressure"] = c["value"] / c["population"]
        c["barrio"] = "city"
        out[grp] = (b.drop(columns="value"), c.drop(columns="value"))
    return out


def window_uplifts(panels: dict, cat: pd.DataFrame, wins: pd.DataFrame, ref_days: int, min_cov: float) -> pd.DataFrame:
    """Per (window, group, barri): log uplift over its weekday-matched ordinary days, and the city's."""
    rows = []
    for grp, (b, c) in panels.items():
        ws_b = PR.window_stats(b, cat, wins, ref_days=ref_days, min_coverage=min_cov)
        ws_c = PR.window_stats(c, cat, wins, ref_days=ref_days, min_coverage=min_cov) if c is not None else None
        r = PR.relative_to_city(ws_b, ws_c)
        rows.append(r.assign(group=grp)[["window", "key", "year", "group", "unit", "uplift", "rel_uplift"]].rename(columns={"unit": "barri"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def drivers(U: pd.DataFrame, rated) -> pd.DataFrame:
    """Per window key and group: median uplift over the rated barris (per edition, then averaged over editions)."""
    u = U[U["barri"].isin(set(rated))]
    per = u.groupby(["key", "window", "group"])["uplift"].median().reset_index()
    return per.groupby(["key", "group"])["uplift"].mean().unstack("group").reset_index()


def crowding_out(U: pd.DataFrame, rated, years=(2024, 2025), n_boot: int = 4000, seed: int = 4) -> dict:
    """Per window, Spearman across rated barris between the tourists' and the residents' uplift."""
    u = U[U["barri"].isin(set(rated)) & U["year"].isin(years)]
    p = u.pivot_table(index=["window", "barri"], columns="group", values="uplift")
    if not {"tourists", "residents"} <= set(p.columns):
        return {"n": 0}
    rho = p.dropna(subset=["tourists", "residents"]).groupby(level=0).apply(
        lambda g: spearmanr(g["tourists"], g["residents"])[0] if len(g) >= 15 else np.nan).dropna()
    if rho.empty:
        return {"n": 0}
    v = rho.to_numpy()
    boot = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(axis=1)
    return {"n": int(len(v)), "mean": float(v.mean()), "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
            "per_window": {k: round(float(x), 3) for k, x in rho.items()}}


def trends(panels: dict, rated, y0: int = 2023, y1: int = 2025, months=range(1, 9)) -> pd.DataFrame:
    """Per barri and group: change of the mean log level, Jan-Aug y0 -> y1, minus the city's change (log)."""
    rows = []
    for grp, (b, c) in panels.items():
        def lvl(df, y):
            d = df[(df["day"].dt.year == y) & df["day"].dt.month.isin(list(months)) & (df["pressure"] > 0)]
            return d.groupby("barrio")["pressure"].apply(lambda s: np.log(s).mean())
        ch = lvl(b, y1) - lvl(b, y0)
        cc = float((lvl(c, y1) - lvl(c, y0)).iloc[0]) if c is not None and len(c) else 0.0
        rows.append(pd.DataFrame({"barri": ch.index, "group": grp, "change": ch.to_numpy(), "rel_change": ch.to_numpy() - cc}))
    t = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["barri", "group", "change", "rel_change"])
    return t[t["barri"].isin(set(rated))]


def displacement(T: pd.DataFrame, up_pct: float = 10, down_pct: float = 10) -> pd.DataFrame:
    p = T.pivot_table(index="barri", columns="group", values="rel_change")
    if not {"tourists", "residents"} <= set(p.columns):
        return pd.DataFrame(columns=["barri", "tourists_pct", "residents_pct"])
    m = (p["tourists"] >= np.log1p(up_pct / 100)) & (p["residents"] <= np.log1p(-down_pct / 100))
    d = p[m][["tourists", "residents"]]
    return pd.DataFrame({"barri": d.index, "tourists_pct": (np.exp(d["tourists"]) - 1) * 100,
                         "residents_pct": (np.exp(d["residents"]) - 1) * 100}).sort_values("tourists_pct", ascending=False)
