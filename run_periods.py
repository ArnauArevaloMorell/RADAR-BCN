"""RADAR-BCN | New approach (Iteration 3, after the mentor session): critical periods on DAILY data.

    python run_periods.py --mode synthetic     # FAKE data, checks the code end to end (~20 s)
    python run_periods.py                      # real data, locally only (risk R10)

Needs (real mode):
  data/telefonica/output_limite_legal_turismo_v2.zip   tourism zip (its daily tables T5 barri x day and T2 city x day)
  data/telefonica/mobility_monthly_od_codemap.csv      written by aggregate_mobility.py in Iteration 2
  data/telefonica/mobility_daily_od.csv.gz             OPTIONAL, for flows: python aggregate_mobility_daily.py MOBILITY_ZIP
  data/public/calendar_bcn_2023_2025.csv               holidays, Christmas/Easter/summer, events (shipped; check the
                                                       rows marked 'verify')

Writes outputs/<mode>/periods/: summary.md (read first), summary.json, tables/, figures/ and
Team101C.CriticalPeriods.v0.1.zip (ratios, uplifts, shares and ranks only: no visitor or trip counts).
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd

import codes as C
import iteration3 as X
import periods as PR
import spillover as sp
import tourism as TM

SURFACE, BLUE, GRAY, INK, INK2, GRID, BASE = X.SURFACE, X.BLUE, X.GRAY, X.INK, X.INK2, X.GRID, X.BASE
SHADE = {"christmas": "#d8e6f7", "easter": "#e7dcf5", "summer": "#f6e7cf"}


def log(m=""):
    print(m, flush=True)


# =========================================================================== figures
def fig_city_daily(city, cal, path, synthetic):
    plt = X._plt()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    s = city.set_index("day")["pressure"]
    ax.plot(s.index, s.rolling(7, center=True, min_periods=4).mean(), color=BLUE, lw=1.6, label="7-day mean")
    ax.plot(s.index, s, color=BLUE, lw=0.5, alpha=0.35, label="daily")
    for _, r in cal[cal["kind"] == "period"].iterrows():
        ax.axvspan(r["start"], r["end"], color=SHADE.get(r["key"], GRID), lw=0, zorder=0)
    for _, r in cal[cal["kind"] == "event"].iterrows():
        ax.axvline(r["start"], color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=0)
    X._style(ax, "y")
    ax.set_ylabel("unique visitors per resident", color=INK2, fontsize=9)
    ax.set_xlim(s.index.min(), s.index.max())
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    ax.set_title("City: daily visitors per resident · shaded: Christmas (blue), Easter (lilac), summer (sand); "
                 "dotted: events" + (" · SYNTHETIC" if synthetic else ""), loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=SURFACE); plt.close(fig)


def fig_weekly_heatmap(wk, cat_b, names, cal, path, synthetic):
    plt = X._plt()
    order = cat_b.sort_values(["type", "ordinary_pressure"], ascending=[True, False]).index
    M = wk.reindex(order)
    fig, ax = plt.subplots(figsize=(12, 13))
    lim = np.nanpercentile(np.abs(M.to_numpy()), 98)
    im = ax.imshow(M.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_yticks(range(len(M)), [f"{textwrap.shorten(str(names.get(c, c)), 26, placeholder='...')} · "
                                  f"{textwrap.shorten(cat_b.loc[c, 'type'], 22, placeholder='...')}" for c in M.index],
                  fontsize=6.2)
    cols = list(M.columns)
    ticks = [i for i, d in enumerate(cols) if d.day <= 7 and d.month in (1, 4, 7, 10)]
    ax.set_xticks(ticks, [f"{cols[i]:%b %Y}" for i in ticks], fontsize=8)
    for _, r in cal[cal["kind"] == "period"].iterrows():
        xs = [i for i, d in enumerate(cols) if r["start"] - pd.Timedelta(days=6) <= d <= r["end"]]
        if xs:
            ax.axvspan(xs[0] - .5, xs[-1] + .5, ymin=1.0, ymax=1.012, color=X.BLUE if r["key"] != "summer" else "#c98a2b",
                       clip_on=False)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.outline.set_visible(False)
    cb.set_label("log(week / barri's median week), minus the city's", fontsize=8, color=INK2)
    ax.set_title("Weekly visitors per resident: each barri against its own normal week, beyond the city · grouped by peak type"
                 + (" · SYNTHETIC" if synthetic else ""), loc="left", fontsize=10.5, color=INK, pad=14)
    fig.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=SURFACE); plt.close(fig)


def fig_uplift_panels(ws, names, eligible, year, path, keys=("christmas", "easter", "summer"), n=12):
    plt = X._plt()
    fig, axes = plt.subplots(1, len(keys), figsize=(12, 4.6))
    for ax, k in zip(np.atleast_1d(axes), keys):
        g = ws[(ws["key"] == k) & (ws["year"] == year) & ws["unit"].isin(eligible)].set_index("unit")["rel_uplift"].dropna()
        if g.empty:
            ax.set_axis_off(); continue
        t = g.nlargest(n)[::-1]
        ax.barh([textwrap.shorten(str(names.get(c, c)), 24, placeholder="...") for c in t.index], (np.exp(t) - 1) * 100,
                color=BLUE)
        X._style(ax, "x"); ax.tick_params(labelsize=7.5)
        ax.set_title(f"{PR.KEY_LABELS[k]} {year}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("% above an ordinary day, beyond the city", fontsize=8, color=INK2)
    fig.suptitle("Within-year contrast: barris whose visitors per resident rise most in each critical period",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=SURFACE); plt.close(fig)


def fig_dispersion(disp, path):
    plt = X._plt()
    d = disp.dropna(subset=["iqr"]).copy()
    d["label"] = d["key"].map(lambda k: PR.KEY_LABELS.get(k, "Jan-Aug average (old view)" if k == "annual_jan_aug" else k)) \
        + " " + d["year"].astype(str)
    d = d.sort_values("iqr")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.2))
    cols = [GRAY if k == "annual_jan_aug" else BLUE for k in d["key"]]
    ax.barh(d["label"], d["iqr"] * 100, color=cols)
    X._style(ax, "x"); ax.tick_params(labelsize=8)
    ax.set_xlabel("spread across barris of the year-on-year change (IQR, log points x100)", fontsize=8.5, color=INK2)
    ax.set_title("Years look alike on average, not in their peaks (grey = Jan-Aug average)", loc="left", fontsize=10.5, color=INK)
    fig.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=SURFACE); plt.close(fig)


def fig_signal(sig, path):
    plt = X._plt()
    t = sig["table"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    cols = [BLUE, GRAY, X.LIGHT_BLUE]
    ax.barh(t["method"][::-1], t["hits"][::-1], color=cols[::-1])
    ax.axvline(t["chance_hits"].iloc[0], color=INK, lw=1, ls=(0, (3, 2)))
    ax.text(t["chance_hits"].iloc[0], 2.45, " chance", fontsize=8, color=INK2)
    for i, (h, p) in enumerate(zip(t["hits"][::-1], t["p_value"][::-1])):
        ax.text(h + 0.08, i, f"{h}  (p={p:.2f})", va="center", fontsize=8.5, color=INK2)
    X._style(ax, "x")
    ax.set_xlabel(f"hits in the top {t['k'].iloc[0]} (barris whose critical-period pressure grew most in "
                  f"{sig['outcome_year']})", fontsize=8.5, color=INK2)
    ax.set_title(f"Signal check: growth in {'/'.join(sig['predictor_keys'])} {sig['predictor_year']} vs "
                 f"{sig['outcome_year']}", loc="left", fontsize=10.5, color=INK)
    fig.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=SURFACE); plt.close(fig)


def fig_catalogue(cat_b, path):
    plt = X._plt()
    v = cat_b["type"].value_counts()[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(v) + 1))
    ax.barh(v.index, v.to_numpy(), color=[GRAY if "no marked" in t else BLUE for t in v.index])
    for i, x in enumerate(v.to_numpy()):
        ax.text(x + 0.2, i, str(x), va="center", fontsize=8.5, color=INK2)
    X._style(ax, "x"); ax.tick_params(labelsize=8.5)
    ax.set_title("Barri catalogue: what drives each barri's peaks (2023-2024)", loc="left", fontsize=10.5, color=INK)
    fig.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=SURFACE); plt.close(fig)


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--config", default="periods_config.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--visitors", choices=list(PR.VISITOR_FILTERS), default=None,
                    help="which visitors count (default: periods_config.json 'visitors'): all | no_regional | "
                         "international | overnight")
    args = ap.parse_args()
    t0 = time.time()
    cfg = PR.load_config(args.config)
    if args.visitors:
        cfg["visitors"] = args.visitors
    syn = args.mode == "synthetic"
    suffix = "" if cfg["visitors"] == "all" else f"_{cfg['visitors']}"
    out = Path(args.out or f"outputs/{args.mode}/periods{suffix}")
    tab, figd = out / "tables", out / "figures"
    for d in (tab, figd):
        d.mkdir(parents=True, exist_ok=True)
    paths = dict(cfg["paths"])
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(cfg["calendar"])
    log(f"RADAR-BCN critical periods · mode={args.mode} · visitors={cfg['visitors']} · config {PR.config_hash(cfg)}")

    log("[1/7] loading daily data")
    if syn:
        from make_synthetic_daily import write_synthetic_daily
        paths.update(write_synthetic_daily(out / "_inputs", pop, cal))
    miss = [f"{k}: {paths[k]}" for k in ("tourism_zip", "codemap") if not Path(paths[k]).exists()]
    if miss:
        log("missing input files:\n  " + "\n  ".join(miss)); sys.exit(1)
    cmap = C.load_codemap(paths["codemap"])
    try:
        tb = TM.load_barrio_day(paths["tourism_zip"], cmap)
        tc = TM.load_city_day(paths["tourism_zip"])
    except ValueError as e:
        log(f"Could not read the daily tourism tables (T5/T2) from {paths['tourism_zip']}:\n  {e}\n"
            "Run `python profile_telefonica.py <tourism zip>` and check that the visitantes_unicos_*_date_dt files "
            "are there; if they are in another zip, set paths.tourism_zip in periods_config.json.")
        sys.exit(1)
    # who is in the city in each window (before filtering): share of Regional visitors (mostly commuters/day-trippers)
    mix_city = tc.dropna(subset=["visitors"]).assign(reg=lambda d: d["visitors"].where(d["origen"] == "Regional", 0),
                                                       intl=lambda d: d["visitors"].where(d["origen"] == "Internacional", 0)) \
        .groupby("day", as_index=False)[["visitors", "reg", "intl"]].sum()
    mix_city = mix_city.assign(barrio="city", regional_share=mix_city["reg"] / mix_city["visitors"],
                               intl_share_all=mix_city["intl"] / mix_city["visitors"])
    tb, tc = PR.filter_visitors(tb, cfg["visitors"]), PR.filter_visitors(tc, cfg["visitors"])
    b, c = PR.daily_panel(tb, tc, pop)
    have_od = Path(paths["mobility_daily"]).exists()
    od = None
    if have_od:
        from aggregate_mobility_daily import load_daily_od
        od = load_daily_od(paths["mobility_daily"], cfg["mobility_segments"])
    dq = {"first_day": f"{b['day'].min():%Y-%m-%d}", "last_day": f"{b['day'].max():%Y-%m-%d}",
          "days": int(b["day"].nunique()), "barris": int(b["barrio"].nunique()),
          "segments_suppressed_share": float(tb["visitors"].isna().mean()),
          "barri_days_all_segments_share": float((b["completeness"] == 1).mean()),
          "city_days": int(c["day"].nunique()) if c is not None else 0,
          "daily_mobility": bool(have_od),
          "daily_mobility_days": int(od["day"].nunique()) if od is not None else 0}
    for k, v in dq.items():
        log(f"    {k}: {v}")

    log("[2/7] day catalogue")
    cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
    cat.drop(columns=["ordinary"]).merge(
        c[["day", "pressure", "intl_share"]].rename(columns={"pressure": "city_visitors_per_resident",
                                                             "intl_share": "city_intl_share"}) if c is not None else
        pd.DataFrame(columns=["day"]), on="day", how="left").to_csv(tab / "day_catalogue.csv", index=False)
    log("    " + ", ".join(f"{k} {v}" for k, v in cat["day_type"].value_counts().items()))

    log("[3/7] critical windows: level and uplift over ordinary days")
    wins = PR.windows(cal)
    mix_w = []
    for col in ("regional_share", "intl_share_all"):
        s = PR.window_stats(mix_city, cat, wins, value=col, ref_days=cfg["ref_days"], min_coverage=cfg["min_window_coverage"])
        mix_w.append(s.set_index("window").assign(**{f"{col}_window": lambda d: d["level"] * 100,
                                                     f"{col}_ordinary": lambda d: d["ref"] * 100})
                     [[f"{col}_window", f"{col}_ordinary"]])
    mix_w = pd.concat(mix_w, axis=1).round(1)
    mix_w.to_csv(tab / "city_visitor_mix_by_window.csv")
    ws_b = PR.window_stats(b, cat, wins, ref_days=cfg["ref_days"], min_coverage=cfg["min_window_coverage"])
    ws_c = PR.window_stats(c, cat, wins, ref_days=cfg["ref_days"], min_coverage=cfg["min_window_coverage"]) if c is not None else None
    ws = PR.relative_to_city(ws_b, ws_c)
    wk_end = PR.weekend_stats(b, cat)
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    eligible = sorted(latest[latest >= PR.MIN_POP].index)
    ws_out = ws.assign(name=ws["unit"].map(names), pct_above_ordinary=(np.exp(ws["uplift"]) - 1) * 100,
                       pct_above_ordinary_beyond_city=(np.exp(ws["rel_uplift"]) - 1) * 100)
    ws_out[["unit", "name", "key", "year", "window", "scope", "level", "ref", "uplift", "rel_uplift",
            "pct_above_ordinary", "pct_above_ordinary_beyond_city", "n_days", "n_ref_days", "coverage"]] \
        .rename(columns={"unit": "neighbourhood_code", "level": "visitors_per_resident_window",
                         "ref": "visitors_per_resident_ordinary"}).round(4).to_csv(tab / "windows_barri.csv", index=False)
    if ws_c is not None:
        ws_c.round(4).drop(columns=["unit"]).to_csv(tab / "windows_city.csv", index=False)
    sanity = PR.event_sanity(ws)
    sanity.assign(name=sanity["barri"].map(names)).round(3).to_csv(tab / "event_sanity.csv", index=False)
    for _, r in sanity.iterrows():
        log(f"    sanity: {r['key']} {r['year']} -> {names.get(r['barri'])} ranks {r['rank_of_73']}/{r['n_barris']} "
            f"({(np.exp(r['rel_uplift']) - 1) * 100:+.0f}% beyond the city)")

    log("[4/7] cross-year change of each window, and the old Jan-Aug view")
    cy = PR.cross_year(ws)
    ann = PR.annual_growth(b, cat, c)
    allcy = pd.concat([cy, ann], ignore_index=True)
    allcy.assign(name=allcy["unit"].map(names)).round(4).rename(columns={"unit": "neighbourhood_code"}) \
        .to_csv(tab / "cross_year.csv", index=False)
    disp = PR.dispersion(allcy, eligible)
    disp.round(4).to_csv(tab / "dispersion_and_persistence.csv", index=False)

    log("[5/7] barri catalogue and weekly profiles (2023-2024 only)")
    upto = int(cfg["signal_check"]["predictor_year"])
    catb = PR.barri_catalogue(ws, wk_end, b, cat, names, upto_year=upto, z_cut=float(cfg["catalogue_z"]))
    catb.round(4).to_csv(tab / "barri_catalogue.csv")
    log("    " + "; ".join(f"{k}: {v}" for k, v in catb["type"].value_counts().items()))
    wk = PR.weekly_profile(b, c)

    log("[6/7] signal check")
    sig = PR.signal_check(allcy, ws, ann, eligible, cfg["signal_check"])
    if sig["run"]:
        st = sig["table"].copy()
        st["top"] = st["top"].map(lambda l: "; ".join(f"{names.get(c, c)} ({c})" for c in l))
        st.round(4).to_csv(tab / "signal_check.csv", index=False)
        for _, r in sig["table"].iterrows():
            log(f"    {r['method']:32s} {r['hits']}/{r['k']} hits (chance {r['chance_hits']:.1f}, p={r['p_value']:.2f}), "
                f"Spearman {r['spearman_vs_outcome']:+.2f}")
    else:
        log(f"    not run: {sig['reason']}")

    log("[7/7] flows in critical windows" + ("" if have_od else " (skipped: no daily mobility file)"))
    sat = PR.saturated_set(b, cat, pop, cfg["saturated"], upto)
    flows = None
    if od is not None:
        flows = PR.flow_windows(od, cat, wins, sat, cfg["ref_days"], cfg["min_window_coverage"],
                                cfg.get("min_ref_daily_trips", 100))
        flows.assign(name=flows["unit"].map(names)).round(4).rename(columns={"unit": "neighbourhood_code"}) \
            .to_csv(tab / "flows_windows.csv", index=False)
        shifts = []
        for _, w in wins[wins["key"].isin(["summer", "easter", "christmas"])].iterrows():
            f = flows[(flows["window"] == w["window"]) & flows["unit"].isin(eligible) & ~flows["unit"].isin(sat)]
            for dest in f.nlargest(5, "inbound_uplift")["unit"]:
                s = PR.top_origin_shifts(od, cat, w, dest, cfg["ref_days"])
                shifts.append({"window": w["window"], "dest": dest, "dest_name": names.get(dest),
                               "origins_gaining_share": "; ".join(f"{names.get(o, o)} {v:+.1f} pp" for o, v in s.items())})
        pd.DataFrame(shifts).to_csv(tab / "flows_origin_shifts.csv", index=False)

    log("figures")
    if c is not None:
        fig_city_daily(c, cal, figd / "city_daily.png", syn)
    fig_weekly_heatmap(wk, catb, names, cal, figd / "weekly_heatmap.png", syn)
    fig_uplift_panels(ws, names, eligible, upto, figd / "uplift_by_period.png")
    fig_dispersion(disp, figd / "dispersion.png")
    fig_catalogue(catb, figd / "barri_catalogue.png")
    if sig["run"]:
        fig_signal(sig, figd / "signal_check.png")

    # summary
    L = [f"# RADAR-BCN critical periods ({args.mode} data) · visitors = {cfg['visitors']} · config {PR.config_hash(cfg)}", ""]
    if syn:
        L += ["> **SYNTHETIC DATA. The generator plants the answer; nothing below is a finding.**", ""]
    L += ["## Data", ""] + [f"- {k}: {v}" for k, v in dq.items()]
    L += ["", "## Day catalogue", "", X.md_table(cat["day_type"].value_counts().rename_axis("day type").reset_index()), ""]
    L += ["## Sanity check: events tied to one barri", "",
          "If the daily data cannot see Primavera Sound at the Fòrum or the Festa de Gràcia, it cannot see subtler things.", ""]
    if len(sanity):
        L += [X.md_table(sanity.assign(name=sanity["barri"].map(names),
                                       pct=(np.exp(sanity["rel_uplift"]) - 1) * 100)[["key", "year", "name", "pct", "rank_of_73", "n_barris"]]
                         .rename(columns={"pct": "% beyond city"})), ""]
    L += ["## City uplift of each window (% above weekday-matched ordinary days)", ""]
    if ws_c is not None:
        L += [X.md_table(ws_c.assign(pct=(np.exp(ws_c["uplift"]) - 1) * 100)[["window", "pct", "n_days"]]
                         .rename(columns={"pct": "% above ordinary"})), ""]
    L += ["## Who is in the city in each window (all visitors, % of unique visitors)", "",
          "Regional = day visitors from the rest of Catalonia (many are commuters). If their share drops in holidays "
          "and summer, a measure that includes them falls exactly when tourism peaks.", "",
          X.md_table(mix_w.reset_index()), ""]
    L += ["## Years look alike on average, not in their peaks", "",
          "Spread across barris of the year-on-year change (IQR) and persistence (Spearman of the 2023->24 change "
          "with the 2024->25 change). Jan-Aug average = the old half-year view.", "",
          X.md_table(disp.round(3)), ""]
    L += ["## Barri catalogue (2023-2024)", "", X.md_table(catb["type"].value_counts().rename_axis("type").reset_index()), ""]
    for t, g in catb.groupby("type"):
        if "no marked" not in t:
            L += [f"- **{t}**: " + ", ".join(f"{n} ({i})" for i, n in g["name"].items())]
    L += ["", "## Signal check", ""]
    if sig["run"]:
        st = sig["table"].drop(columns=["top"])
        L += [f"Predictor: relative change of {', '.join(sig['predictor_keys'])} {sig['predictor_year']} vs "
              f"{sig['predictor_year'] - 1}. Outcome: the same windows {sig['outcome_year']} vs {sig['outcome_year'] - 1}; "
              f"hit = top {int((1 - cfg['signal_check']['hit_quantile']) * 100)}% ({sig['n_hits_possible']} of "
              f"{sig['universe']} barris). Defined in periods_config.json before the run.", "", X.md_table(st.round(3)), "",
              "Read with care: a window that was unusually high in one year tends to fall back the next (regression to "
              "the mean), so single-window changes often correlate NEGATIVELY from one year to the next (see the "
              "persistence column above). A predictor that survives that is a real signal; one that does not is noise.", "",
              "Top 10 of the new predictor: " + ", ".join(f"{names.get(c)} ({c}){' ✓' if c in sig['hits'] else ''}"
                                                         for c in sig["table"].iloc[0]["top"]), ""]
    else:
        L += [f"Not run: {sig['reason']}", ""]
    L += ["## Saturated set used for flows", "", ", ".join(f"{names.get(s)} ({s})" for s in sat), ""]
    if flows is not None:
        f = flows[flows["key"].isin(["summer", "easter", "christmas"]) & flows["unit"].isin(eligible) & ~flows["unit"].isin(sat)]
        top = f.sort_values("inbound_uplift", ascending=False).groupby("window").head(5)
        L += ["## Flows: destinations with the largest rise in inbound visitor trips (not saturated)", "",
              X.md_table(top.assign(name=top["unit"].map(names), pct=(np.exp(top["inbound_uplift"]) - 1) * 100)
                         [["window", "name", "pct", "sat_share_change_pp"]].rename(columns={"pct": "% above ordinary"}).round(1)), ""]
    L += ["## Files", "", "tables/: day_catalogue, windows_barri, windows_city, cross_year, dispersion_and_persistence, "
          "barri_catalogue, signal_check, event_sanity, flows_windows, flows_origin_shifts", "",
          "figures/: city_daily, weekly_heatmap, uplift_by_period, dispersion, barri_catalogue, signal_check"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summ = {"mode": args.mode, "visitors": cfg["visitors"], "config_hash": PR.config_hash(cfg), "config": cfg, "data": dq,
            "day_types": cat["day_type"].value_counts().to_dict(), "event_sanity": sanity.to_dict(orient="records"),
            "catalogue_types": catb["type"].value_counts().to_dict(), "saturated": sat,
            "signal_check": ({k: v for k, v in sig.items() if k != "table"} | {"table": sig["table"].to_dict(orient="records")})
            if sig["run"] else sig, "runtime_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(X.to_jsonable(summ), indent=2, ensure_ascii=False), encoding="utf-8")
    bundle = X.zip_dir(out, out / f"Team101C.CriticalPeriods{suffix}.v0.1.zip")
    log(f"\nDone in {time.time() - t0:.0f} s. Read {out / 'summary.md'} first. Bundle: {bundle}")
    if not syn:
        log("The bundle is derived from confidential Telefónica data: share it only as the team agreed (risk R10).")


if __name__ == "__main__":
    main()
