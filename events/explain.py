"""RADAR-BCN | Explain one event: which visitor groups rise or fall in which barris, and on which days.

    python -m events.explain --event sant_joan
    python -m events.explain --event sant_joan --barris "la Barceloneta" Sarrià
    python -m events.explain --event primavera --ref-days 35     # compare with the old window
    python -m events.explain --event sant_joan --mode synthetic

For every edition: the event days (and whether they are holidays or weekends), then, per barri and per visitor
group, the change on the event days vs the barri's ordinary days within --ref-days before and after (same
weekdays where available). Groups: everyone from outside Barcelona, international, national (rest of Spain),
regional (rest of Catalonia, mostly commuters), and overnight tourists. Percentages only (risk R10).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shared import barris as sp
from shared import codes as C
from events import model as EV
from shared import periods as PR
from events import run as RE
from shared import tourism as TM

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"everyone": None, "international": [("Internacional", "Turista"), ("Internacional", "Excursionista")],
          "national": [("Nacional", "Turista"), ("Nacional", "Excursionista")], "regional": [("Regional", "Excursionista")],
          "overnight": [("Internacional", "Turista"), ("Nacional", "Turista")]}


def filt(td, keep):
    if keep is None:
        return td
    k = pd.MultiIndex.from_frame(td[["origen", "tipo"]])
    return td[k.isin(keep)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", required=True, help="event key, e.g. sant_joan, primavera, mwc")
    ap.add_argument("--barris", nargs="*", default=None, help="barri names or codes (default: the 4 that rise most and the 4 that fall most)")
    ap.add_argument("--ref-days", type=int, default=14)
    ap.add_argument("--keep-holiday", action="store_true",
                    help="keep the event's own public holiday in the window (default: cut it off, e.g. Sant Joan = 23 June only)")
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    a = ap.parse_args()
    base = PR.load_config(ROOT / "config" / "periods_config.json")
    paths = dict(base["paths"])
    pop = sp.load_population(paths["population"])
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"]
    cal = PR.load_calendar(base["calendar"])
    if a.mode == "synthetic":
        from synthetic.daily_data import write_synthetic_daily
        paths.update(write_synthetic_daily(ROOT / "outputs" / "synthetic" / "forecast" / "_inputs", pop, cal))
    cmap = C.load_codemap(paths["codemap"])
    tb, tc = TM.load_barrio_day(paths["tourism_zip"], cmap), TM.load_city_day(paths["tourism_zip"])
    geo = EV.load_geometry(ROOT / "data" / "public" / "barris.geojson")
    reg = EV.load_register(ROOT / "data" / "public" / "event_register.csv")
    inst = RE.trim_holidays(EV.event_instances(cal, reg, geo), cal, keep_own=a.keep_holiday)
    inst = inst[inst["key"] == a.event]
    if inst.empty:
        raise SystemExit(f"No event '{a.event}'. Keys: {', '.join(sorted(EV.event_instances(cal, reg, geo)['key'].unique()))}")
    by_name = {C.name_key(n): c for c, n in names.items()}
    pick = None
    if a.barris:
        pick = [b if b in names.index else by_name.get(C.name_key(b)) for b in a.barris]
        pick = [b for b in pick if b]
    latest = pop[pop["year"] == pop["year"].max()].set_index("neighbourhood_code")["resident_population"]
    eligible = set(latest[latest >= sp.DEFAULT_MIN_POP].index)
    pct = lambda v: (np.exp(v) - 1) * 100
    res = {}
    for g, keep in GROUPS.items():
        b, c = PR.daily_panel(filt(tb, keep), filt(tc, keep), pop)
        cat = PR.day_catalogue(pd.DatetimeIndex(b["day"].unique()), cal)
        for _, ev in inst.iterrows():
            cat2 = EV.event_catalogue(cat, ev)
            w = pd.DataFrame([{"start": ev["start"], "end": ev["end"], "key": ev["key"], "year": int(ev["year"]),
                               "window": ev["window"], "scope": ev["scope"]}])
            ws = PR.window_stats(b, cat2, w, ref_days=a.ref_days, min_coverage=0.5)
            wc = PR.window_stats(c, cat2, w, ref_days=a.ref_days, min_coverage=0.5)
            for _, r in ws.iterrows():
                res[(ev["window"], r["unit"], g)] = r["uplift"]
            if len(wc):
                res[(ev["window"], "city", g)] = wc["uplift"].iloc[0]
    R = pd.Series(res).rename_axis(["edition", "barri", "group"]).unstack("group")
    print(f"\n{a.event}: change on the event days vs the barri's ordinary days within {a.ref_days} days before and after\n")
    for _, ev in inst.iterrows():
        days = pd.date_range(ev["start"], ev["end"])
        hol = set(cal.loc[cal["kind"] == "holiday"].apply(lambda r: tuple(pd.date_range(r["start"], r["end"])), axis=1).explode())
        lab = ", ".join(f"{d:%a %d %b}" + (" (holiday)" if d in hol else " (weekend)" if d.day_of_week >= 5 else "") for d in days)
        print(f"== {ev['window']}: {lab}")
        if ev["window"] not in R.index.get_level_values(0):
            print("   outside the data range\n")
            continue
        e = R.loc[ev["window"]]
        rows = pick or (list(e.loc[e.index.isin(eligible)].sort_values("everyone").dropna().index[-4:][::-1]) +
                        list(e.loc[e.index.isin(eligible)].sort_values("everyone").dropna().index[:4]))
        rows = (["city"] if "city" in e.index else []) + [r for r in rows if r in e.index]
        t = e.loc[rows, [g for g in GROUPS if g in e.columns]].apply(pct).round(0)
        t.index = [("WHOLE CITY" if r == "city" else names.get(r, r)) for r in rows]
        print(t.to_string(float_format=lambda v: f"{v:+.0f}%"))
        print()
    print("Read it like this: if 'regional' falls everywhere on a holiday while 'international' and 'overnight' rise at the")
    print("beach, the commuters' day off is hiding the event. Percentages only; derived from confidential data (R10).")


if __name__ == "__main__":
    main()
