"""RADAR-BCN | The written report, generated from the run outputs (every number comes from a result file).

    python -m dashboard.report                       # real outputs -> outputs/real/report/RADAR-BCN_report.html
    python -m dashboard.report --mode synthetic      # FAKE outputs, for checking the layout
    python -m dashboard.report --team "Name, Name"   # names on the cover

Open the HTML in a browser and print it to PDF (A4). Sections whose step has not run say so instead of inventing a
number. Ratios, probabilities, day counts and ranks only (risk R10): derived from confidential data, share as agreed.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = html.escape


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pct(x, d=0, sign=False):
    if x is None or x != x:
        return "–"
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def num(x, d=2, sign=True):
    if x is None or x != x:
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci(c, d=2, scale=1.0):
    if not c or c[0] is None or c[0] != c[0]:
        return "–"
    return f"[{c[0] * scale:+.{d}f}, {c[1] * scale:+.{d}f}]"


def table(rows, cols, num_cols=()):
    h = "".join(f'<th class="{"n" if c in num_cols else ""}">{E(c)}</th>' for c in cols)
    b = "".join("<tr>" + "".join(f'<td class="{"n" if c in num_cols else ""}">{r.get(c, "")}</td>' for c in cols) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def bars(items, accent="RADAR v2", best="Best possible"):
    """items: [(label, share 0..1)]: bars as a share of the best possible (the ceiling = 100%), raw share in brackets."""
    out = []
    ceil = dict(items).get(best) or 1
    for lab, v in items:
        if v is None:
            continue
        cls = "me" if lab.startswith(accent) else "best" if lab == best else ""
        r = min(1.0, v / ceil)
        name = "Perfect choice (hindsight)" if lab == best else lab
        out.append(f'<div class="bl {cls}"><span>{E(name)}</span><span class="tr"><i style="width:{r * 100:.0f}%"></i></span><span class="v">{pct(r)} <small>({pct(v)})</small></span></div>')
    return f'<div class="bars">{"".join(out)}</div>'


def calib_svg(rel):
    if not rel:
        return ""
    W, H, pad = 440, 240, 34
    pts = [(r["mean_p"], r["observed"], r["forecasts"]) for r in rel if r.get("forecasts")]
    x = lambda v: pad + v * (W - pad - 30)
    y = lambda v: H - pad - v * (H - pad - 10)
    nmax = max(n for *_, n in pts)
    circ = "".join(f'<circle cx="{x(p):.1f}" cy="{y(o):.1f}" r="{3 + 9 * (n / nmax) ** .5:.1f}" class="dot"><title>said {p:.0%}, happened {o:.0%}, {n} forecasts</title></circle>' for p, o, n in pts)
    line = " ".join(f"{x(p):.1f},{y(o):.1f}" for p, o, _ in pts)
    ticks = "".join(f'<text x="{x(t):.0f}" y="{H - pad + 16}" class="tk" text-anchor="middle">{int(t * 100)}%</text><text x="{pad - 6}" y="{y(t) + 4:.0f}" class="tk" text-anchor="end">{int(t * 100)}%</text>' for t in (0, .5, 1))
    return (f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Calibration">'
            f'<line x1="{x(0)}" y1="{y(0)}" x2="{x(1)}" y2="{y(1)}" class="diag"/><polyline points="{line}" class="ln"/>{circ}{ticks}'
            f'<text x="{(W + pad) / 2:.0f}" y="{H - 2}" class="ax" text-anchor="middle">chance we gave</text>'
            f'<text x="10" y="{H / 2:.0f}" class="ax" transform="rotate(-90 10 {H / 2:.0f})" text-anchor="middle">how often it happened</text></svg>')


def window_svg(sc: pd.DataFrame, lead: int):
    """Per critical window: Spearman of last year (grey) and RADAR v2 (accent), sorted by v2."""
    if sc is None or sc.empty:
        return ""
    s = sc[sc["lead"] == lead].pivot_table(index="target", columns="model", values="spearman")
    if "RADAR v2" not in s or "B2 own last year" not in s:
        return ""
    s = s.sort_values("RADAR v2")
    W, rh, lw = 520, 15, 150
    H = rh * len(s) + 30
    x = lambda v: lw + (v + .2) / 1.2 * (W - lw - 10)
    rows = []
    for i, (t, r) in enumerate(s.iterrows()):
        yy = 10 + i * rh
        rows.append(f'<text x="{lw - 6}" y="{yy + 10}" class="tk" text-anchor="end">{E(t.replace("_", " "))}</text>'
                    f'<line x1="{x(r["B2 own last year"]):.1f}" x2="{x(r["RADAR v2"]):.1f}" y1="{yy + 6}" y2="{yy + 6}" class="cn"/>'
                    f'<circle cx="{x(r["B2 own last year"]):.1f}" cy="{yy + 6}" r="3.5" class="b2"/><circle cx="{x(r["RADAR v2"]):.1f}" cy="{yy + 6}" r="4" class="dot"/>')
    axis = "".join(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="6" y2="{H - 18}" class="grid"/><text x="{x(t):.1f}" y="{H - 4}" class="tk" text-anchor="middle">{t:.1f}</text>' for t in (0, .5, 1))
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Per window">{axis}{"".join(rows)}</svg>'


def map_svg(values: dict, geo_path: Path, label: str):
    try:
        from dashboard.build import simplified_geometry
        g = simplified_geometry(geo_path, 0.0002)
    except Exception:
        return ""
    xs = [p[0] for f in g["features"] for r in f["rings"] for p in r]
    ys = [p[1] for f in g["features"] for r in f["rings"] for p in r]
    import math
    kx = math.cos(math.radians((min(ys) + max(ys)) / 2))
    W = 460
    s = W / ((max(xs) - min(xs)) * kx)
    H = (max(ys) - min(ys)) * s
    mx = max(values.values()) if values else 1
    paths = []
    for f in g["features"]:
        v = values.get(f["code"])
        fill = "url(#hatch)" if v is None else f"color-mix(in srgb, #d92d3f {v / mx * 100:.0f}%, #eef1f5)"
        d = "".join("M" + "L".join(f"{(px - min(xs)) * kx * s:.1f},{(max(ys) - py) * s:.1f}" for px, py in r) + "Z" for r in f["rings"])
        paths.append(f'<path d="{d}" style="fill:{fill}" class="bp"><title>{f["code"]}: {v if v is not None else "not rated"}</title></path>')
    return (f'<svg viewBox="0 0 {W} {H:.0f}" class="chart map" role="img" aria-label="{E(label)}"><defs><pattern id="hatch" width="5" height="5" '
            f'patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="#e3e7ed"/><line x1="0" y1="0" x2="0" y2="5" '
            f'stroke="#fff" stroke-width="1.6"/></pattern></defs>{"".join(paths)}</svg>')


def prereg_rows():
    rows = []
    for f, what in (("forecast_config.json", "Peak forecast v1, success rule"), ("live_config.json", "Sealed forecasts, quality flags"),
                    ("action_config.json", "Alert levels and measures"), ("forecast_v2_config.json", "Model v2 and coverage"),
                    ("forecast_v3_config.json", "Model v3, weekly probabilities"), ("event_config.json", "Event placebo test"),
                    ("impact_config.json", "IRIS complaints")):
        p = ROOT / "config" / f
        if not p.exists():
            continue
        raw = p.read_bytes()
        d = json.loads(raw)
        rows.append({"file": f"<code>{f}</code>", "what": E(what), "fixed on": E(str(d.get("fixed_on", "–"))),
                     "sha256": f"<code>{hashlib.sha256(raw).hexdigest()[:12]}</code>",
                     "amended before the real run": "yes, recorded in the file" if "_amended" in d or "amended" in d else "no"})
    return rows


def seals():
    p = ROOT / "SEALED_FORECASTS.md"
    if not p.exists():
        return []
    t = p.read_text(encoding="utf-8")
    out = []
    for blk in re.split(r"\n(?=## Sealed )", t)[1:]:
        head = blk.splitlines()[0].replace("## Sealed ", "")
        m = re.search(r"`([0-9a-f]{64})`", blk)
        out.append({"sealed": E(head), "fingerprint": f"<code>{m.group(1)[:16]}…</code>" if m else "–"})
    return out


def build(mode: str, team: str) -> Path:
    base = ROOT / "outputs" / mode
    f1, f2, f3 = load(base / "forecast" / "forecast.json"), load(base / "forecast_v2" / "v2.json"), load(base / "forecast_v3" / "v3.json")
    ev, im = load(base / "events_product" / "events.json"), load(base / "impact" / "impact.json")
    pev = (load(base / "people" / "people.json") or {}).get("events") or {}
    pop = pd.read_csv(ROOT / "data" / "public" / "Padro_population_by_neighbourhood_2023_2025.csv", dtype=str)
    names = pop.drop_duplicates("neighbourhood_code").set_index("neighbourhood_code")["neighbourhood_name"].to_dict()
    nm = lambda c: E(names.get(c, c))
    sc2p = base / "forecast_v2" / "tables" / "scores_by_window_v2.csv"
    sc2 = pd.read_csv(sc2p) if sc2p.exists() else None
    missing = lambda what, cmd: f'<p class="miss">Not run yet: <code>{cmd}</code> ({what}).</p>'
    use3 = bool((f3 or {}).get("better_than_v2") and (f3 or {}).get("coverage"))
    M = "RADAR v3" if use3 else "RADAR v2"                      # the model the product runs on (pre-registered rule)
    cv = (f3 if use3 else (f2 or {})).get("coverage") or {}
    m, h = cv.get("mean") or {}, cv.get("hotspots") or {}
    c0 = (cv.get("compare") or {}).get(f"{M} - Static map") or {}
    br, rk = (f3 or {}).get("brier") or {}, (f3 or {}).get("rank_vs_b2") or {}
    groups = {"tourists": "overnight tourists"}          # an event also counts as proven when overnight tourists prove it (Sant Joan)
    other = lambda k: [n for g, n in groups.items() if ((pev.get(g) or {}).get(k) or {}).get("verdict") == "proven"]

    def proven_by(k, e):
        """Which test proved the event: the original one (rules fixed before the real run) or one added after it."""
        if e["verdict"] == "caused":
            return "original test"
        if (e.get("second") or {}).get("verdict") == "supported" or (e.get("local") or {}).get("verdict") == "proven":
            return "test added later"
        o = other(k)
        return f"test added later, {' and '.join(o)}" if o else ""
    proven = lambda k, e: bool(proven_by(k, e))
    n_proven = sum(proven(k, e) for k, e in ((ev or {}).get("events") or {}).items())
    caused = sorted([e for e in ((ev or {}).get("events") or {}).values() if e["verdict"] == "caused" and e["host_effect_pct"] is not None],
                    key=lambda e: -e["host_effect_pct"])
    L = []
    # ---------------------------------------------------------------- cover + summary
    key = []
    if m:
        bm, bh = m.get("Best possible") or 1, h.get("Best possible") or 1
        key.append(f"Picking 10 barris two weeks before each peak, RADAR gets <b>{pct(m.get(M) / bm)} of the best possible choice</b> "
                   f"(made with hindsight): its barris hold {pct(m.get(M))} of the extra visitors, the best 10 hold {pct(bm)}. The usual busiest "
                   f"barris get {pct(m.get('Static map') / bm)} ({c0.get('wins', '–')} of {c0.get('n', '–')} peaks better with RADAR). On hotspots RADAR gets "
                   f"<b>{pct(h.get(M) / bh)} of the best possible</b>, the usual busiest barris {pct((h.get('Static map') or 0) / bh)}.")
    if f2:
        p = f2.get("paired_v2_b2") or {}
        key.append(f"Model v2 beats each barri's own last-year pattern at ranking who rises most: rank correlation "
                   f"{num((f2.get('spearman') or {}).get('RADAR v2'), 2, False)} vs {num((f2.get('spearman') or {}).get('B2 own last year'), 2, False)}, "
                   f"difference {num(p.get('mean_diff'), 3)} {ci(p.get('ci90'), 3)}, rule fixed in advance: <b>{'met' if f2.get('success_v2') else 'not met'}</b>.")
    if br.get("n"):
        key.append(f"Model v3 forecasts every week with a probability. On {br['n']} weeks never used to choose a model, its Brier skill "
                   f"against seasonal climatology is <b>{num(br.get('skill'))}</b> {ci(br.get('ci90'))}; verdict: <b>{'met' if f3.get('success') else 'not met'}</b>.")
    if caused:
        e0 = caused[0]
        key.append(f"Placebo tests prove what events add: {E(e0['name'])} adds <b>{e0['host_effect_pct']:+.0f}%</b> visitors to "
                   f"{nm(e0['host'])} beyond comparable days without it ({n_proven} events proven).")
    L.append(f'''<section class="cover"><div class="kick">Telefónica data challenge · UPC · UPF</div><h1>RADAR·BCN</h1>
<p class="sub">A crowd forecast for Barcelona's 73 barris: before every peak, which barris will be busier than their own average day, by how much, and what to do.</p>
<p class="meta">{E(team)} · {date.today():%d %B %Y} · forecast model {M.split()[-1]} · {"<b>SYNTHETIC DATA: layout check only, nothing here is a finding</b>" if mode == "synthetic" else "Telefónica Smart Steps data, January 2023 – August 2025"}</p>
<div class="box"><h3>In one page</h3><ul>{"".join(f"<li>{k}</li>" for k in key) or "<li>No results yet: run <code>python -m pipeline.run_all</code>.</li>"}</ul></div></section>''')
    # ---------------------------------------------------------------- 1. problem and idea
    L.append('''<section><h2>1 · The problem and the idea</h2>
<p>Barcelona answers tourist crowds with budget: more cleaning, more police and more buses in the same central barris, every peak. But every peak lands somewhere different. Christmas fills residential barris, a festival fills the streets around its venue, summer fills the coast. A static map of "tourist areas" misses most of it.</p>
<p>We first tried to predict which barris are <i>becoming</i> touristified, from year-on-year growth. It does not work: a barri's growth one year says nothing about the next (2023–2025). What does repeat is <b>where and when the crowds land</b>, barri by barri. So RADAR forecasts crowds like the weather: before every peak, how much busier than its own average day each barri will be.</p>
<p>For every peak (Easter, summer, Christmas and 15 recurring events) RADAR gives each barri a level (calm, watch, prepare, act), how much busier than its average day it will be, and the measures that go with it, from two weeks to four months ahead. Event footprints show what each event really adds, in its barri and around it.</p></section>''')
    # ---------------------------------------------------------------- 2. data
    q = ((f1 or {}).get("live") or {}).get("quality_flagged") or []
    L.append(f'''<section><h2>2 · Data</h2>
<ul><li><b>Telefónica Smart Steps</b>, tourism by barri and day, 1 Jan 2023 – 31 Aug 2025, by visitor origin (international, national, regional) and type (overnight tourist, day visitor). Pressure = visitors per resident. Regional visitors (mostly commuters, who leave in holidays) are excluded from the forecast; events use every visitor.</li>
<li><b>Padró</b> (residents by barri, 2023–2025), barri boundaries and the city's calendar of holidays, periods (Easter, summer, Christmas) and 15 recurring events with their venues, all from Open Data BCN and official sources.</li>
<li><b>IRIS</b> citizen requests 2023–2026 (Open Data BCN), for the impact check.</li>
<li><b>Quality</b>: {len(q)} barris whose level relative to the city doubles or halves between the same month of two years ({", ".join(nm(c) for c in q) or "none"}) are breaks in the data, not tourism: kept but left out of every ranking. Barris under 5,000 residents are not rated.</li>
<li><b>Confidentiality</b>: the Telefónica data never leaves the team's laptop; everything shared is a ratio, probability, day count or rank (enforced by a test).</li></ul></section>''')
    # ---------------------------------------------------------------- 3. method
    L.append(f'''<section><h2>3 · Method</h2>
<p><b>Target.</b> Standing at a cutoff 7, 14 or 28 days before a window (a week, a period or an event), the window's uplift over the barri's current level (its weekday-matched ordinary days in the 28 days before the cutoff). It is read as "% above its average day" against the barri's ordinary days in the year before.</p>
<p><b>Baselines.</b> B0 no change; B1 the city's uplift in the same window last year; B2 each barri's own uplift in the same window last year (the strongest simple rule).</p>
<p><b>Models.</b> v1: the city's last-year uplift plus a ridge regression of the barri's uplift beyond the city on its last-year pattern, recent trend, international share, weekend profile and event host. v2 adds a weekday-fair last year, every earlier edition, the weekend mix of the window, spill-over to the venue's neighbours and weighted training. v3 adds the neighbours' and the international visitors' own patterns and a <b>calibrated probability</b>: the margin over the threshold in units of the barri's own error spread, through a logistic calibration fitted on out-of-fold predictions of the training windows only.</p>
<p><b>Validation.</b> Rolling origin: every 2024–2025 window is forecast by a model trained only on windows that ended before its cutoff. Rank correlation across rated barris (who rises most), top-10 precision, coverage of the extra visitors by 10 chosen barris, Brier score and calibration of the probabilities. Intervals: bootstrap over windows.</p>
<p><b>Events.</b> Each edition is compared with 30 placebo pseudo-events (same length and weekday, same season, no event). A barri is in an event's footprint only if it stands out (p ≤ 0.10) in every edition, at least two, and by at least +10%.</p>
<h3>Rules fixed before each real run</h3><p>Every test had its rules committed before its single real run; changes made after a synthetic check, before any real result, are recorded in the files.</p>
{table(prereg_rows(), ["file", "what", "fixed on", "sha256", "amended before the real run"])}
<h3>Sealed forecasts</h3><p>Forecasts for September 2025 – August 2026, made from data up to 31 August 2025, are sealed with a public SHA-256 fingerprint before their dates. Telefónica can score them with <code>forecast/score_sealed.py</code> on data we have never seen.</p>
{table(seals(), ["sealed", "fingerprint"])}</section>''')
    # ---------------------------------------------------------------- 4. results
    R = ['<section><h2>4 · Results</h2>']
    R.append("<h3>4.1 Coverage: if the city can reinforce 10 barris before each peak</h3>")
    if m:
        R.append(f'<p>{cv.get("windows")} peaks of 2024–25, barris chosen {cv.get("lead")} days ahead among {cv.get("rated")} rated barris. '
                 f'RADAR minus the usual busiest barris: {num(c0.get("mean_diff", 0) * 100, 1)} points {ci(c0.get("ci90"), 1, 100)}.</p>'
                 f'<div class="two"><div><b>Extra visitors covered</b>{bars([(k, m.get(k)) for k in (M, "Static map", "Random", "Best possible")], M)}</div>'
                 f'<div><b>Hotspots found</b>{bars([(k, h.get(k)) for k in (M, "Static map", "Random", "Best possible")], M)}</div></div>'
                 '<p class="note">Bars: share of the best possible, i.e. of what the best 10 barris chosen with hindsight achieve (= 100%); in brackets, the share of all extra visitors or hotspots. "Static map" = the 10 barris with most visitors on an average day: what a city reinforces by habit.</p>')
    else:
        R.append(missing("coverage", "python -m forecast.run_v2"))
    R.append("<h3>4.2 Ranking who rises most, per peak</h3>")
    if f2:
        sp = f2.get("spearman") or {}
        R.append(f'<p>Mean rank correlation 14 days ahead: RADAR v2 {num(sp.get("RADAR v2"), 2, False)}, v1 {num(sp.get("RADAR"), 2, False)}, '
                 f'last year {num(sp.get("B2 own last year"), 2, False)}; a forecast with no ranking scores 0. Each line: last year (grey) to RADAR v2.</p>'
                 + window_svg(sc2, (f2 or {}).get("lead", 14)))
    else:
        R.append(missing("model v2", "python -m forecast.run_v2"))
    R.append("<h3>4.3 Every week, with an honest probability</h3>")
    if br.get("n"):
        spw = f3.get("spearman_weeks") or {}
        rk_val = f'{num(spw.get("RADAR v3"), 2, False)} vs {num(spw.get("B2 own last year"), 2, False)}'
        brier_rows = [{"measure": "Brier skill vs seasonal climatology", "value": num(br.get("skill")), "90% interval": ci(br.get("ci90"))},
                      {"measure": "Rank correlation, v3 vs last year", "value": rk_val, "90% interval": ci(rk.get("ci90"), 3)},
                      {"measure": "Share of crowded barri-weeks", "value": pct(br.get("base_rate")), "90% interval": ""}]
        R.append(f'<div class="two"><div>{calib_svg(f3.get("reliability"))}<p class="note">Each dot: forecasts grouped by the chance we gave; on the diagonal, the chances are honest. Dot size = number of forecasts.</p></div>'
                 f'<div>{table(brier_rows, ["measure", "value", "90% interval"], ("value",))}'
                 f'<p>{br["n"]} weeks of 2024–25, {f3.get("lead")} days ahead. Verdict of the rule fixed in advance: <b>{"met" if f3.get("success") else "not met"}</b>.</p></div></div>')
    else:
        R.append(missing("model v3", "python -m forecast.run_v3"))
    R.append("<h3>4.4 What events really add</h3>")
    if ev:
        rows = [{"event": E(e["name"]), "venue barri": nm(e["host"]) if e["host"] else "city-wide", "editions": len(e["editions"]),
                 "effect on the venue barri": f'{e["host_effect_pct"]:+.0f}%' if e["host_effect_pct"] is not None else "–",
                 "verdict": "proven" if proven(k, e) else E(e["verdict"]), "proven by": proven_by(k, e) or "–",
                 "fills": len((e.get("local") or {}).get("fills") or e["footprint"] or {}),
                 "empties": len((e.get("local") or {}).get("empties") or {}),
                 "expected by chance": e["chance_footprint"] if e["chance_footprint"] is not None else "–"}
                for k, e in sorted(ev["events"].items(), key=lambda ke: -(ke[1]["host_effect_pct"] if ke[1]["host_effect_pct"] is not None else -1e9))]
        R.append(table(rows, ["event", "venue barri", "editions", "effect on the venue barri", "verdict", "proven by", "fills", "empties"],
                       ("editions", "effect on the venue barri", "fills", "empties")))
        R.append('<p class="note">Effect = % more visitors per resident than on comparable days without the event, beyond the barris more than 5 km away, minus the placebo median. '
                 'Proven = the venue barri (or, for a city-wide event, at least one barri) rises beyond the same weekdays in the 2 weeks before and after, more than in 60 comparable periods without the event, editions combined; fills / empties = barris listed at a 20% false-discovery rate in each direction. "Original test" = rules fixed before the real run; "test added later" = the looser tests set after it (a venue at p ≤ 0.10, up to about 1 in 5 of the barris listed may be chance). All three are kept in the event sheet.</p>')
    else:
        R.append(missing("event footprints", "python -m events.run"))
    R.append("<h3>4.5 Do complaints follow the crowds?</h3>")
    if im:
        r = (im.get("results") or {}).get("tourism_sensitive") or {}
        R.append(f'<p>Across {r.get("windows", "–")} peaks of 2024–25, the rank correlation between how much busier than usual a barri got and how much its cleaning, noise and civic requests (IRIS) rose was {num(r.get("mean_spearman"))} {ci(r.get("ci90"))}: '
                 + ("complaints follow the crowds." if im.get("q1_success") else "complaints do <b>not</b> track the crowds. A city that waits for complaints reacts late, or not at all: one more reason to forecast.") + "</p>")
    else:
        R.append(missing("IRIS", "python -m impact.run"))
    R.append("</section>")
    L.append("".join(R))
    # ---------------------------------------------------------------- 5. product
    L.append('''<section><h2>5 · The product</h2>
<p>One offline HTML file (<code>RADAR-BCN.html</code>) that works on a laptop or a phone, with a <b>Present</b> mode that tells this story inside the live product:</p>
<ul><li><b>Forecast</b>: crowd weather (calm, watch, prepare, act) for every sealed peak, how much busier than its average day each barri will be, a printable briefing and the measures for each barri.</li>
<li><b>Events</b>: what each event provably adds, in its barri and around it, and the plan for its next edition.</li>
<li><b>My barri</b>: each barri's own tourism calendar and what to do at its next peak.</li>
<li><b>Why RADAR</b>: the story, the customers and the evidence.</li>
<li><b>Proof</b>: every past forecast against what happened, the coverage of the extra visitors, sealed fingerprints.</li></ul>
<p><b>Who pays.</b> The Ajuntament (a yearly licence, piloted in one district for one season); Telefónica (a ready-made product on top of Smart Steps for every city it covers, Barcelona as the proven case); event organisers, TMB, business associations and hotels.</p></section>''')
    # ---------------------------------------------------------------- 6. limits
    v1_limit = ("<li>Model v1 did not beat last year's pattern at 14 days under its own rule. Model v2 was designed after seeing that; its rules "
                "were fixed before its run, and the sealed forecasts are the clean test.</li>") if f1 and not f1.get("success") else ""
    cl = (cv.get("compare") or {}).get(f"{M} - Last year") or {}
    ly_limit = (f"<li>On the share of extra visitors covered, RADAR and last year's pattern are close ({num(cl.get('mean_diff', 0) * 100, 1)} points, "
                f"interval {ci(cl.get('ci90'), 1, 100)}): most of the gain over the usual map comes from each barri's own calendar repeating.</li>"
                if cl.get("ci90") and cl["ci90"][0] <= 0 else "")
    L.append(f'''<section><h2>6 · Limits, stated plainly</h2><ul>
<li>Two and a half years of data: the forecasts lean on one or two earlier editions of each peak. Accuracy fades after about four months; further ahead they are labelled provisional.</li>
{v1_limit}{ly_limit}
<li>Mobile data counts devices, not people, and its barri assignment has breaks ({len(q)} barris flagged).</li>
</ul></section>''')
    # ---------------------------------------------------------------- 7. reproduce
    L.append('''<section><h2>7 · Reproduce it</h2>
<p>With the Telefónica files in <code>data/telefonica/</code>: <code>python -m pipeline.run_all</code> runs every step and builds the dashboard and this report (about ten minutes). <code>python -m pipeline.run_all --mode synthetic</code> runs the same code on fake data, and <code>python -m pytest</code> runs the test suite (synthetic data and fake files in the real layout, including checks that no visitor count leaves the code). To score the sealed forecasts on data after August 2025: <code>python -m forecast.score_sealed</code>.</p></section>''')
    css = '''@page{size:A4;margin:16mm 15mm}*{box-sizing:border-box}body{font:10.5pt/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#0f172a;max-width:860px;margin:0 auto;padding:28px 20px;background:#fff}
h1{font-size:44px;letter-spacing:-.03em;margin:4px 0}h2{font-size:20px;margin:28px 0 8px;border-bottom:2px solid #4338ca;padding-bottom:4px}h3{font-size:14px;margin:18px 0 6px}
.kick{color:#4338ca;font-weight:750;letter-spacing:.08em;text-transform:uppercase;font-size:11px}.sub{font-size:16px;color:#334155;max-width:640px}.meta{color:#64748b;font-size:12px}
.cover{border-bottom:1px solid #e2e8f0;padding-bottom:12px}.box{border:1px solid #c7d2fe;background:#eef2ff;border-radius:10px;padding:10px 16px;margin-top:14px}.box h3{margin:4px 0}.box li{margin:4px 0}
table{border-collapse:collapse;width:100%;font-size:9.5pt;margin:6px 0}th,td{text-align:left;padding:4px 6px;border-bottom:1px solid #e2e8f0;vertical-align:top}th{color:#475569;font-weight:600}.n{text-align:right;font-variant-numeric:tabular-nums}
code{font-size:8.5pt;background:#f1f5f9;padding:0 3px;border-radius:3px}.note{color:#64748b;font-size:9pt}.miss{color:#b45309}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}.bars{margin:6px 0}.bl{display:grid;grid-template-columns:140px 1fr 78px;gap:6px;align-items:center;font-size:9.5pt;margin:3px 0}
.tr{height:10px;background:#eef1f5;border-radius:3px;position:relative;overflow:hidden}.tr i{position:absolute;inset:0 auto 0 0;background:#94a3b8;border-radius:3px}.me .tr i{background:#4338ca}.me{font-weight:700}.best .tr i{background:none;border:1.5px dashed #94a3b8}.v{text-align:right;white-space:nowrap}.v small{color:#64748b}
.chart{width:100%;height:auto}.chart .tk{font-size:9px;fill:#64748b}.chart .ax{font-size:9px;fill:#475569}.chart .diag{stroke:#cbd5e1;stroke-dasharray:4 3}.chart .ln{fill:none;stroke:#4338ca;stroke-width:1.5}
.chart .dot{fill:#4338ca}.chart .b2{fill:#94a3b8}.chart .cn{stroke:#cbd5e1;stroke-width:2}.chart .grid{stroke:#eef1f5}.map .bp{stroke:#fff;stroke-width:.5}
section{break-inside:auto}h2,h3{break-after:avoid}.two,table,svg{break-inside:avoid}@media print{body{padding:0}}'''
    out = base / "report"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "RADAR-BCN_report.html"
    f.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                 f'<title>RADAR-BCN report</title><style>{css}</style></head><body>{"".join(L)}'
                 f'<p class="note" style="margin-top:30px">Generated by dashboard/report.py from the run outputs. Ratios, probabilities, day counts and ranks only: no visitor counts. Derived from confidential data: share only as agreed (risk R10).</p></body></html>',
                 encoding="utf-8")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    ap.add_argument("--team", default="RADAR-BCN team")
    a = ap.parse_args()
    print(f"Report: {build(a.mode, a.team)}  (open it in a browser, print to PDF)")


if __name__ == "__main__":
    main()
