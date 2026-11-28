"""RADAR-BCN | Build the dashboard: one self-contained HTML file (no internet needed) from run_forecast.py outputs.

    python build_dashboard.py                    # real outputs -> outputs/real/dashboard/RADAR-BCN.html (local only, R10)
    python build_dashboard.py --mode synthetic   # FAKE outputs, for checking the page

Run run_forecast.py first. The page holds percentages, ranks and correlations only (no visitor counts), but it is
derived from confidential data: it stays in outputs/real/ and is shared only as agreed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import periods as PR
import spillover as sp

ROOT = Path(__file__).resolve().parent


def simplified_geometry(path: Path, tol: float = 0.00004) -> dict:
    import geopandas as gpd
    g = gpd.read_file(path)
    g["code"] = g["BARRI"].astype(str).str.zfill(2)
    g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    feats = []
    for _, r in g.iterrows():
        geom = r.geometry
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        rings = [[[round(x, 5), round(y, 5)] for x, y in poly.exterior.coords] for poly in polys]
        feats.append({"code": r["code"], "rings": rings})
    return {"features": feats}


def load(mode: str) -> dict:
    base = ROOT / "outputs" / mode / "forecast"
    tab = base / "tables"
    need = [tab / "predictions_uplift_pct.csv", tab / "scores_by_window.csv", tab / "summary_by_lead.csv", base / "forecast.json"]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit("Run `python run_forecast.py" + (" --mode synthetic" if mode == "synthetic" else "") +
                         "` first. Missing:\n  " + "\n  ".join(miss))
    pred = pd.read_csv(tab / "predictions_uplift_pct.csv", dtype={"barri": str})
    sc = pd.read_csv(tab / "scores_by_window.csv")
    summ = pd.read_csv(tab / "summary_by_lead.csv")
    fj = json.loads((base / "forecast.json").read_text(encoding="utf-8"))
    live_f = base / "live" / "live_forecasts.csv"
    live = pd.read_csv(live_f, dtype={"barri": str}) if live_f.exists() else pd.DataFrame()
    return {"pred": pred, "scores": sc, "summary": summ, "forecast": fj, "live": live}


def build(mode: str) -> Path:
    d = load(mode)
    cfg = json.loads((ROOT / "forecast_config.json").read_text(encoding="utf-8"))
    pcfg = PR.load_config(ROOT / "periods_config.json")
    pop = sp.load_population(ROOT / pcfg["paths"]["population"])
    latest = pop[pop["year"] == pop["year"].max()]
    names = latest.set_index("neighbourhood_code")["neighbourhood_name"].to_dict()
    eligible = sorted(latest.loc[latest["resident_population"] >= PR.MIN_POP, "neighbourhood_code"])
    cal = PR.load_calendar(ROOT / pcfg["calendar"])
    w = PR.windows(cal)
    w["target"] = w["key"] + "_" + w["year"].astype(str)
    dates = w.drop_duplicates("target").set_index("target")[["start", "end", "name"]]
    label = lambda t: str(dates.loc[t, "name"]) if t in dates.index else t

    windows = []
    # sealed (live) windows
    lv = d["live"]
    if len(lv):
        for t, g in lv.groupby("target", sort=False):
            windows.append({"id": f"live:{t}", "target": t, "group": "sealed", "label": label(t),
                            "start": str(g["start"].iloc[0]), "end": str(g["end"].iloc[0]), "kind": g["kind"].iloc[0],
                            "leads": {str(int(g["lead"].iloc[0])): {
                                "forecast": {r.barri: round(float(r.forecast_pct), 1) for r in g.itertuples()},
                                "seasonal": {r.barri: round(float(r.seasonal_naive_pct), 1) for r in g.itertuples()}}},
                            "host": sorted(g.loc[g["host"] == 1, "barri"].tolist()),
                            "model": str(g["model_used"].iloc[0])})
    # backtested windows
    pr, sc = d["pred"], d["scores"]
    for t, g in pr.sort_values(["year"]).groupby("target", sort=False):
        leads = {}
        for L, gl in g.groupby("lead"):
            s = sc[(sc["target"] == t) & (sc["lead"] == L)].set_index("model")
            leads[str(int(L))] = {
                "forecast": dict(zip(gl["barri"], gl["RADAR_pct"].round(1))),
                "seasonal": dict(zip(gl["barri"], gl["B2 own last year_pct"].round(1))),
                "actual": {b: (None if pd.isna(v) else round(float(v), 1)) for b, v in zip(gl["barri"], gl["actual_pct"])},
                "score": {m: {"spearman": round(float(s.loc[m, "spearman"]), 3),
                              "topk": None if pd.isna(s.loc[m, "top_k_precision"]) else round(float(s.loc[m, "top_k_precision"]), 2)}
                          for m in ("RADAR", "B2 own last year") if m in s.index}}
        st = dates.loc[t] if t in dates.index else None
        windows.append({"id": f"bt:{t}", "target": t, "group": "backtest", "label": label(t),
                        "start": f"{st['start']:%Y-%m-%d}" if st is not None else "", "end": f"{st['end']:%Y-%m-%d}" if st is not None else "",
                        "kind": g["kind"].iloc[0], "leads": leads, "host": sorted(g.loc[g["host"] == 1, "barri"].unique().tolist())})
    summ = d["summary"]
    evidence = [{"lead": int(r.lead), "model": r.model, "windows": int(r.windows), "spearman": round(float(r.spearman), 3),
                 "topk": None if pd.isna(r.top_k_precision) else round(float(r.top_k_precision), 2), "chance": round(float(r.chance), 2)}
                for r in summ.itertuples()]
    fj = d["forecast"]
    payload = {"mode": mode, "names": names, "eligible": eligible, "windows": windows, "evidence": evidence,
               "verdict": {"success": fj.get("success"), "radar": fj.get("radar_spearman"), "b2": fj.get("b2_spearman"),
                           "paired": fj.get("paired_vs_b2"), "lead": cfg["primary_lead_days"], "definition": cfg["visitors_primary"]},
               "seal": {"sha256": (fj.get("live") or {}).get("sha256"), "data_end": (fj.get("live") or {}).get("data_end")},
               "quality": (fj.get("live") or {}).get("quality_flagged", []),
               "confidence": (fj.get("live") or {}).get("confidence", {}),
               "topk": cfg["top_k"], "geo": simplified_geometry(ROOT / "data" / "public" / "barris.geojson")}
    out = ROOT / "outputs" / mode / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    f = out / "RADAR-BCN.html"
    f.write_text(html, encoding="utf-8")
    return f


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RADAR-BCN</title>
<style>
:root{--bg:#f7f6f2;--card:#ffffff;--ink:#16150f;--ink2:#5b5a54;--line:#e2e0d8;--accent:#2a63d6;--up:#d9572b;--down:#2a78d6;--na:#d8d6ce;--ok:#1d8a4e}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121310;--card:#1b1c18;--ink:#f1efe8;--ink2:#a9a79e;--line:#2e2f29;--accent:#7aa2ff;--up:#ff8a5c;--down:#6aa7ff;--na:#3a3b35;--ok:#4cc28a}}
:root[data-theme="dark"]{--bg:#121310;--card:#1b1c18;--ink:#f1efe8;--ink2:#a9a79e;--line:#2e2f29;--accent:#7aa2ff;--up:#ff8a5c;--down:#6aa7ff;--na:#3a3b35;--ok:#4cc28a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:20px 24px 8px;display:flex;flex-wrap:wrap;gap:8px 24px;align-items:baseline}
h1{font-size:22px;margin:0;letter-spacing:-.01em}h1 span{color:var(--accent)}.sub{color:var(--ink2);margin:0}
.badge{background:#c0392b;color:#fff;border-radius:4px;padding:2px 8px;font-size:12px;font-weight:600}
.controls{display:flex;flex-wrap:wrap;gap:10px 16px;padding:8px 24px 14px;align-items:center}
select{max-width:calc(100vw - 110px)}select,button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 10px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}.seg button{border:0;border-radius:0}
.seg button.on{background:var(--accent);color:#fff}.seg button:disabled{opacity:.4}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(300px,1fr);gap:16px;padding:0 24px 24px}
@media (max-width:900px){main{grid-template-columns:1fr;padding:0 16px 16px}header,.controls{padding-left:16px;padding-right:16px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card h2{font-size:15px;margin:0 0 4px}.card p.note{color:var(--ink2);margin:0 0 10px;font-size:13px}
svg.map{width:100%;height:auto;display:block}svg.map path{stroke:var(--card);stroke-width:.6;cursor:pointer}
svg.map path.host{stroke:var(--ink);stroke-width:1.6}svg.map path.qf{stroke:var(--ink2);stroke-width:1.2;stroke-dasharray:3 2}svg.map path.sel{stroke:var(--accent);stroke-width:2.2}
.legend{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--ink2);margin-top:8px;flex-wrap:wrap}
.legend .bar{height:10px;width:180px;border-radius:3px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:8px;margin-bottom:12px}main>section{min-width:0}
.kpi{border:1px solid var(--line);border-radius:8px;padding:8px 10px}.kpi b{display:block;font-size:20px}.kpi span{font-size:12px;color:var(--ink2)}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line)}
th{color:var(--ink2);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.barcell{position:relative}.barcell i{position:absolute;left:0;top:30%;height:40%;background:var(--up);opacity:.25;border-radius:2px}
.ok{color:var(--ok);font-weight:700}.tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 18px rgba(0,0,0,.15);display:none;max-width:260px;z-index:5}
.full{grid-column:1/-1}.small{font-size:12px;color:var(--ink2)}code{font-size:11px;word-break:break-all}
.profile svg{width:100%;height:auto}
</style></head><body>
<header><h1>RADAR<span>·</span>BCN</h1><p class="sub">Which barris will rise most in the next tourist peak — forecast weeks ahead from Telefónica mobile data</p><span id="badge"></span></header>
<div class="controls">
 <label>Window <select id="win"></select></label>
 <label id="leadwrap">Days ahead <select id="lead"></select></label>
 <span class="seg" id="view"><button data-v="forecast" class="on">Forecast</button><button data-v="actual">Actual</button><button data-v="error">Error</button></span>
 <button id="theme" title="Light / dark">◐</button>
</div>
<main>
 <section class="card"><h2 id="maptitle"></h2><p class="note" id="mapnote"></p><svg class="map" id="map" viewBox="0 0 1000 800" role="img" aria-label="Map of Barcelona's barris"></svg>
  <div class="legend" id="legend"></div></section>
 <section class="card"><div class="kpis" id="kpis"></div><h2 id="toptitle"></h2><p class="note" id="topnote"></p><table id="top"></table></section>
 <section class="card full profile" id="profile"><h2>Barri profile</h2><p class="note">Click a barri on the map to see its forecasts across every window.</p></section>
 <section class="card full"><h2>Evidence: backtest on every critical window of 2024–2025</h2><p class="note" id="vnote"></p><table id="ev"></table>
  <p class="small" id="seal"></p></section>
</main>
<div class="tip" id="tip"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id), N=D.names, ELIG=new Set(D.eligible), QF=new Set(D.quality||[]);
const fmt=v=>v==null||isNaN(v)?'–':(v>0?'+':'')+v.toFixed(1)+'%';
if(D.mode==='synthetic')$('badge').innerHTML='<span class="badge">SYNTHETIC DATA — not a finding</span>';
// theme
try{const t=localStorage.getItem('radar-theme');if(t)document.documentElement.dataset.theme=t}catch(e){}
$('theme').onclick=()=>{const r=document.documentElement,cur=r.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'),n=cur==='dark'?'light':'dark';r.dataset.theme=n;try{localStorage.setItem('radar-theme',n)}catch(e){};draw()};
// projection
let mnx=1e9,mxx=-1e9,mny=1e9,mxy=-1e9;D.geo.features.forEach(f=>f.rings.forEach(r=>r.forEach(([x,y])=>{mnx=Math.min(mnx,x);mxx=Math.max(mxx,x);mny=Math.min(mny,y);mxy=Math.max(mxy,y)})));
const kx=Math.cos((mny+mxy)/2*Math.PI/180),sc=Math.min(1000/((mxx-mnx)*kx),800/(mxy-mny)),H=(mxy-mny)*sc,W=(mxx-mnx)*kx*sc;
$('map').setAttribute('viewBox',`0 0 ${Math.ceil(W)} ${Math.ceil(H)}`);
const P=([x,y])=>[((x-mnx)*kx*sc).toFixed(1),((mxy-y)*sc).toFixed(1)];
const svgNS='http://www.w3.org/2000/svg',paths={};
D.geo.features.forEach(f=>{const p=document.createElementNS(svgNS,'path');p.setAttribute('d',f.rings.map(r=>'M'+r.map(P).join('L')+'Z').join(''));p.dataset.code=f.code;$('map').appendChild(p);paths[f.code]=p;
 p.onmousemove=e=>tip(e,f.code);p.onmouseleave=()=>$('tip').style.display='none';p.onclick=()=>{SEL=f.code;draw();profile(f.code)}});
// windows
const sel=$('win');const groups={sealed:'Sealed forecasts (data up to '+(D.seal.data_end||'')+')',backtest:'Backtest 2024–2025 (forecast vs what happened)'};
for(const g of ['sealed','backtest']){const og=document.createElement('optgroup');og.label=groups[g];D.windows.filter(w=>w.group===g).forEach(w=>{const o=document.createElement('option');o.value=w.id;o.textContent=`${w.label} · ${w.start}${w.end&&w.end!==w.start?' → '+w.end:''}`;og.appendChild(o)});if(og.children.length)sel.appendChild(og)}
let VIEW='forecast',SEL=null;
document.querySelectorAll('#view button').forEach(b=>b.onclick=()=>{if(b.disabled)return;VIEW=b.dataset.v;document.querySelectorAll('#view button').forEach(x=>x.classList.toggle('on',x===b));draw()});
sel.onchange=()=>{fillLeads();draw()};$('lead').onchange=draw;
function cur(){return D.windows.find(w=>w.id===sel.value)}
function fillLeads(){const w=cur(),ls=Object.keys(w.leads).sort((a,b)=>a-b),l=$('lead');l.innerHTML='';ls.forEach(x=>{const o=document.createElement('option');o.value=x;o.textContent=x+' days';l.appendChild(o)});
 const pref=ls.includes(String(D.verdict.lead))?String(D.verdict.lead):ls[0];l.value=pref;$('leadwrap').style.display=w.group==='sealed'?'none':'';
 const bt=w.group==='backtest';document.querySelectorAll('#view button').forEach(b=>{if(b.dataset.v!=='forecast')b.disabled=!bt});if(!bt&&VIEW!=='forecast'){VIEW='forecast';document.querySelectorAll('#view button').forEach(x=>x.classList.toggle('on',x.dataset.v==='forecast'))}}
function med(a){a=a.filter(v=>v!=null&&!isNaN(v)).sort((x,y)=>x-y);return a.length?a[Math.floor(a.length/2)]:0}
function data(){const w=cur(),L=w.leads[$('lead').value||Object.keys(w.leads)[0]];const codes=Object.keys(N);
 const f=L.forecast,a=L.actual||{};const mf=med(codes.filter(c=>ELIG.has(c)).map(c=>f[c])),ma=med(codes.filter(c=>ELIG.has(c)).map(c=>a[c]));
 const val={};codes.forEach(c=>{const fv=f[c],av=a[c];val[c]=VIEW==='forecast'?(fv==null?null:fv-mf):VIEW==='actual'?(av==null?null:av-ma):(fv==null||av==null?null:(fv-mf)-(av-ma))});return {w,L,val,mf,ma}}
function color(v,m){if(v==null)return getComputedStyle(document.documentElement).getPropertyValue('--na');const t=Math.max(-1,Math.min(1,v/m));const up=getComputedStyle(document.documentElement).getPropertyValue('--up').trim(),dn=getComputedStyle(document.documentElement).getPropertyValue('--down').trim();
 return `color-mix(in srgb, ${t>=0?up:dn} ${Math.round(Math.abs(t)*100)}%, ${getComputedStyle(document.documentElement).getPropertyValue('--card').trim()})`}
function draw(){const {w,L,val,mf,ma}=data();const vs=Object.entries(val).filter(([c,v])=>v!=null&&ELIG.has(c)).map(([c,v])=>Math.abs(v)).sort((a,b)=>a-b);const m=vs.length?Math.max(1,vs[Math.floor(vs.length*.95)]):1;
 Object.entries(paths).forEach(([c,p])=>{p.style.fill=ELIG.has(c)?color(val[c],m):getComputedStyle(document.documentElement).getPropertyValue('--na');p.classList.toggle('host',w.host.includes(c));p.classList.toggle('qf',QF.has(c));p.classList.toggle('sel',c===SEL)});
 const vt={forecast:'Forecast rise beyond the city',actual:'Actual rise beyond the city',error:'Forecast minus actual (beyond the city)'}[VIEW];
 $('maptitle').textContent=`${w.label} — ${vt}`;
 $('mapnote').textContent=(w.group==='sealed'?`Sealed forecast, ${Object.keys(w.leads)[0]} days ahead of the window. `:`Backtest: forecast ${$('lead').value} days ahead with data available then. `)+`City-wide shift: forecast ${fmt(mf)}`+(w.group==='backtest'?`, actual ${fmt(ma)}`:'')+`. Outlined: event venue barri. Grey: under 5,000 residents (not rated).`+(QF.size?` Dashed: data-quality warning (${QF.size}), left out of the ranking.`:'');
 $('legend').innerHTML=`<span>${VIEW==='error'?'forecast too low':'rises less'}</span><span class="bar" style="background:linear-gradient(90deg,var(--down),var(--card),var(--up))"></span><span>${VIEW==='error'?'forecast too high':'rises more'}</span><span>±${m.toFixed(0)} pp</span>`;
 kpis(w,L);topList(w,L,mf,ma)}
function kpis(w,L){let h='';if(w.group==='backtest'&&L.score){const r=L.score.RADAR||{},b=L.score['B2 own last year']||{};
 h=`<div class="kpi"><b>${(r.spearman??0).toFixed(2)}</b><span>RADAR rank correlation</span></div><div class="kpi"><b>${(b.spearman??0).toFixed(2)}</b><span>last-year pattern alone</span></div><div class="kpi"><b>${r.topk==null?'–':Math.round(r.topk*D.topk)+'/'+D.topk}</b><span>top-${D.topk} risers caught (chance ≈ ${Math.round(D.topk*D.topk/D.eligible.length)})</span></div>`}
 else{const lead=+Object.keys(w.leads)[0];const ev=D.evidence.filter(e=>e.model==='RADAR');const near=ev.reduce((a,e)=>Math.abs(e.lead-lead)<Math.abs(a.lead-lead)?e:a,ev[0]||{lead:0,spearman:0});
 h=`<div class="kpi"><b>${lead}</b><span>days ahead (from ${D.seal.data_end})</span></div><div class="kpi"><b>${near?near.spearman.toFixed(2):'–'}</b><span>backtest correlation at ${near?near.lead:'–'} days</span></div><div class="kpi"><b>${(D.confidence[w.target]||'–')}</b><span>confidence</span></div>`}
 $('kpis').innerHTML=h}
function topList(w,L,mf,ma){const codes=Object.keys(L.forecast).filter(c=>ELIG.has(c)&&!(w.group==='sealed'&&QF.has(c)));const tf=codes.sort((a,b)=>L.forecast[b]-L.forecast[a]).slice(0,D.topk);
 const act=L.actual||{};const truth=new Set(Object.keys(act).filter(c=>ELIG.has(c)&&act[c]!=null).sort((a,b)=>act[b]-act[a]).slice(0,D.topk));
 $('toptitle').textContent=`Top ${D.topk} forecast risers`;$('topnote').textContent=w.group==='backtest'?'✓ = really among the top risers in this window.':'Ranked by forecast rise over each barri’s own level in the last 4 weeks of data; vs city removes the city-wide shift.';
 const mx=Math.max(...tf.map(c=>Math.abs(L.forecast[c]-mf)),1);
 $('top').innerHTML=`<tr><th>#</th><th>Barri</th><th class="num">Forecast</th><th class="num">vs city</th>${w.group==='backtest'?'<th class="num">Actual</th><th></th>':''}</tr>`+tf.map((c,i)=>`<tr><td>${i+1}</td><td class="barcell"><i style="width:${Math.max(4,100*Math.max(0,L.forecast[c]-mf)/mx)}%"></i>${N[c]}${w.host.includes(c)?' ★':''}</td><td class="num">${fmt(L.forecast[c])}</td><td class="num">${(L.forecast[c]-mf>0?'+':'')+(L.forecast[c]-mf).toFixed(1)} pp</td>${w.group==='backtest'?`<td class="num">${fmt(act[c])}</td><td>${truth.has(c)?'<span class="ok">✓</span>':''}</td>`:''}</tr>`).join('')}
function tip(e,c){const {w,L}=data();const t=$('tip');const f=L.forecast[c],a=(L.actual||{})[c],s=(L.seasonal||{})[c];
 t.innerHTML=`<b>${N[c]}</b>${ELIG.has(c)?'':' <span class="small">(not rated)</span>'}${QF.has(c)?'<br><span class="small">⚠ data-quality warning: its level vs the city doubles or halves between years (data break), left out of rankings</span>':''}<br>Forecast ${fmt(f)}${s!=null?` · last-year pattern ${fmt(s)}`:''}${w.group==='backtest'?`<br>Actual ${fmt(a)}`:''}`;
 t.style.display='block';t.style.left=Math.min(e.clientX+14,innerWidth-270)+'px';t.style.top=(e.clientY+14)+'px'}
function profile(c){const lead=String(D.verdict.lead);const rows=[...D.windows].sort((x,y)=>(x.start||'').localeCompare(y.start||'')).map(w=>{const L=w.leads[lead]||w.leads[Object.keys(w.leads)[0]];return {w,f:L.forecast[c],a:(L.actual||{})[c]}}).filter(r=>r.f!=null);
 const mx=Math.max(...rows.map(r=>Math.max(Math.abs(r.f),Math.abs(r.a||0))),1),bw=Math.max(8,Math.floor(940/rows.length)),h=180,z=h/2;
 let s=`<svg viewBox="0 0 ${rows.length*bw+40} ${h+70}"><line x1="30" x2="${rows.length*bw+30}" y1="${z}" y2="${z}" stroke="var(--line)"/>`;
 rows.forEach((r,i)=>{const x=30+i*bw,hf=r.f/mx*(z-6);s+=`<rect x="${x+2}" y="${hf>0?z-hf:z}" width="${bw/2-2}" height="${Math.abs(hf)}" fill="var(--up)"><title>${r.w.label}: forecast ${fmt(r.f)}</title></rect>`;
  if(r.a!=null){const ha=r.a/mx*(z-6);s+=`<rect x="${x+bw/2}" y="${ha>0?z-ha:z}" width="${bw/2-2}" height="${Math.abs(ha)}" fill="var(--down)"><title>${r.w.label}: actual ${fmt(r.a)}</title></rect>`}
  s+=`<text x="${x+bw/2}" y="${h+8}" font-size="9" fill="var(--ink2)" transform="rotate(50 ${x+bw/2} ${h+8})">${r.w.target}</text>`});
 $('profile').innerHTML=`<h2>${N[c]} — forecast (orange) and actual (blue) rise in every window</h2><p class="note">${lead}-day forecasts for the backtest windows; sealed windows at their own lead. Rise over the barri’s own recent level.</p>`+s+'</svg>'}
// evidence
(function(){const v=D.verdict,p=v.paired||{};$('vnote').innerHTML=`Each 2024–2025 window was forecast using only the data available at the time. Score: rank correlation across barris between forecast and actual rise (who rises most). Pre-registered test at ${v.lead} days ahead (visitor definition: ${v.definition}): RADAR ${(v.radar??0).toFixed(2)} vs last-year pattern ${(v.b2??0).toFixed(2)}; difference ${(p.mean_diff??0).toFixed(3)}, 90% interval [${(p.ci90||[0,0])[0].toFixed(3)}, ${(p.ci90||[0,0])[1].toFixed(3)}] — <b>${v.success?'met':'not met'}</b> (the rule required the whole interval above 0).`;
 const rows=D.evidence.filter(e=>e.model==='RADAR'||e.model==='B2 own last year');$('ev').innerHTML='<tr><th>Days ahead</th><th>Model</th><th class="num">Windows</th><th class="num">Rank correlation</th><th class="num">Top-'+D.topk+' caught</th><th class="num">Chance</th></tr>'+rows.map(e=>`<tr><td>${e.lead}</td><td>${e.model==='RADAR'?'RADAR':'Last-year pattern'}</td><td class="num">${e.windows}</td><td class="num">${e.spearman.toFixed(2)}</td><td class="num">${e.topk==null?'–':Math.round(e.topk*100)+'%'}</td><td class="num">${Math.round(e.chance*100)}%</td></tr>`).join('');
 $('seal').innerHTML=D.seal.sha256?`Sealed forecasts fingerprint (sha256 of live_forecasts.csv): <code>${D.seal.sha256}</code>`:''})();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
sel.selectedIndex=0;fillLeads();draw();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "synthetic"), default="real")
    f = build(ap.parse_args().mode)
    print(f"Dashboard: {f}  (open it in a browser)")


if __name__ == "__main__":
    main()
