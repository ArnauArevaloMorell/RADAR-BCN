"""RADAR-BCN | Open data: download public datasets and reduce them to small per-barri tables.

    python open_data.py --step list          # what the portals offer (no downloads)
    python open_data.py --step download      # raw files -> data/open_raw/   (gitignored, can be large)
    python open_data.py --step aggregate     # per-barri tables -> data/public/open/   (small, public, commit them)
    python open_data.py                      # all three

Sources (all public):
  * Ajuntament de Barcelona, Open Data BCN (CC BY 4.0): IRIS citizen requests (one CSV per year), tourist housing
    register (HUT), areas of tourist intensity, effects on residents, HUT density, PEUAT zoning map.
  * Inside Airbnb, Barcelona (insideairbnb.com, CC BY 4.0 as stated on the site: check): latest listings and the
    reviews file (one row per review with its date).

Only per-barri aggregates are written to data/public/open/: no addresses, coordinates, names or free text.
The script prints the columns it found in every file; if a column is not recognised it says so and stops that source.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import codes as C

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "open_raw"                       # large downloads (IRIS, Airbnb): gitignored
RAW_SMALL = ROOT / "data" / "public" / "open" / "raw"   # small public files committed to the repo (GPKG layers, HUT register)
OUT = ROOT / "data" / "public" / "open"
CKAN = "https://opendata-ajuntament.barcelona.cat/data/api/3/action/package_show?id="
AIRBNB_PAGE = "https://insideairbnb.com/get-the-data/"
UA = {"User-Agent": "RADAR-BCN open-data fetcher (research)"}
YEARS = (2023, 2024, 2025, 2026)       # 2026: IRIS after the Telefonica data, to check the sealed forecasts
DATASETS = {
    "iris": "iris",
    "hut": "habitatges-us-turistic",
    "intensity": "intensitat-activitat-turistica",
    "effects": "afectacions-turistiques",
    "hut_density": "densitat-huts",
    "peuat": "mapa-peuat",
    "green": "afectacions-turistiques-a-espais-verds",
    "poi": "punts-informacio-turistica",
}


def log(m=""):
    print(m, flush=True)


# =========================================================================== download
def _get(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def _save(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log(f"    have {dest.relative_to(ROOT)}")
        return dest
    log(f"    downloading {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    log(f"    -> {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def ckan_resources(dataset: str) -> list[dict]:
    js = json.loads(_get(CKAN + dataset))
    return [{"name": r.get("name") or "", "format": (r.get("format") or "").lower(), "url": r.get("url") or ""}
            for r in js["result"]["resources"]]


def pick_resources(key: str, res: list[dict], years=YEARS) -> list[dict]:
    """Which resources to download for each dataset."""
    if key == "iris":
        out = [r for r in res if r["format"] == "csv" and any(str(y) in r["name"] + r["url"] for y in years)]
        return sorted(out, key=lambda r: r["name"])
    if key in ("hut", "poi"):
        csv = [r for r in res if r["format"] == "csv"]
        return csv[:1] if csv else []
    gpkg = [r for r in res if r["format"] in ("gpkg", "geopackage") or r["url"].lower().endswith(".gpkg")]
    return gpkg[-1:] if gpkg else [r for r in res if r["url"].lower().endswith((".zip",))][-1:]


def airbnb_links(html: str) -> dict:
    """Latest Barcelona snapshot links on the Inside Airbnb data page."""
    found = re.findall(r'https?://data\.insideairbnb\.com/spain/catalonia/barcelona/(\d{4}-\d{2}-\d{2})/(data|visualisations)/([\w.]+)', html)
    if not found:
        return {}
    latest = max(d for d, _, _ in found)
    return {"date": latest, **{f"{kind}/{name}": f"https://data.insideairbnb.com/spain/catalonia/barcelona/{latest}/{kind}/{name}"
                               for d, kind, name in found if d == latest}}


def step_list():
    for key, ds in DATASETS.items():
        try:
            res = ckan_resources(ds)
            log(f"[{key}] {ds}: {len(res)} resources")
            for r in res:
                log(f"    {r['format']:6s} {r['name']}")
        except Exception as e:                                  # noqa: BLE001
            log(f"[{key}] {ds}: could not read the portal ({e})")
    try:
        links = airbnb_links(_get(AIRBNB_PAGE).decode("utf-8", "ignore"))
        log(f"[airbnb] latest Barcelona snapshot: {links.get('date', 'not found')}")
        for k in sorted(links):
            if k != "date":
                log(f"    {k}")
    except Exception as e:                                      # noqa: BLE001
        log(f"[airbnb] could not read {AIRBNB_PAGE} ({e})")


def step_download(years=YEARS):
    for key, ds in DATASETS.items():
        try:
            for r in pick_resources(key, ckan_resources(ds), years):
                ext = Path(r["url"].split("?")[0]).suffix or "." + r["format"]
                name = re.sub(r"[^\w.-]+", "_", r["name"] or Path(r["url"]).name)
                _save(r["url"], RAW / key / (name if name.endswith(ext) else name + ext))
        except Exception as e:                                  # noqa: BLE001
            log(f"[{key}] download failed: {e}")
    try:
        links = airbnb_links(_get(AIRBNB_PAGE).decode("utf-8", "ignore"))
        if not links:
            log("[airbnb] no Barcelona links found: download listings.csv.gz and reviews.csv by hand into data/open_raw/airbnb/")
        for k in ("data/listings.csv.gz", "visualisations/reviews.csv", "visualisations/neighbourhoods.geojson"):
            if k in links:
                _save(links[k], RAW / "airbnb" / f"{links['date']}_{Path(k).name}")
    except Exception as e:                                      # noqa: BLE001
        log(f"[airbnb] download failed: {e}. Download listings.csv.gz and reviews.csv by hand into data/open_raw/airbnb/")


# =========================================================================== reading helpers
def read_any(path: Path, **kw) -> pd.DataFrame:
    """CSV with unknown encoding and separator (Open Data BCN mixes them)."""
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = gzip.decompress(raw)
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    head = txt[:5000]
    sep = max([",", ";", "\t", "|"], key=head.count)
    return pd.read_csv(io.StringIO(txt), sep=sep, dtype=str, keep_default_na=False, low_memory=False, **kw)


def _col(df: pd.DataFrame, *cands) -> str | None:
    up = {c.upper().strip(): c for c in df.columns}
    for c in cands:
        if c.upper() in up:
            return up[c.upper()]
    return None


def name_codes(population: pd.DataFrame) -> dict:
    p = population.drop_duplicates("neighbourhood_code")
    return {C.name_key(n): c for n, c in zip(p["neighbourhood_name"], p["neighbourhood_code"])}


def to_code(values: pd.Series, keys: dict) -> pd.Series:
    """Barri codes '01'..'73' from a code column (1-2 digits) or from names."""
    v = values.astype(str).str.strip()
    num = pd.to_numeric(v, errors="coerce")
    filled = v.ne("") & v.str.lower().ne("nan")
    if filled.any() and num[filled].notna().mean() > 0.9:          # a code column (empty cells = no location)
        return num.map(lambda x: f"{int(x):02d}" if pd.notna(x) and 1 <= x <= 73 else None)
    return v.map(lambda s: keys.get(C.name_key(s)))


# =========================================================================== aggregations
IRIS_COLS = {"CODI_BARRI", "BARRI_CODI", "CODI BARRI", "BARRI", "NOM_BARRI", "DATA_ALTA", "DATA ALTA", "ANY_DATA_ALTA",
             "MES_DATA_ALTA", "DIA_DATA_ALTA", "TIPUS", "TIPUS_PETICIO", "AREA", "AMBIT", "TEMA", "ELEMENT"}


def _sniff(path: Path) -> tuple[str, str]:
    head = Path(path).open("rb").read(1 << 20)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        enc = "utf-16"
    else:
        try:
            head.decode("utf-8")
            enc = "utf-8-sig"
        except UnicodeDecodeError:
            enc = "latin-1"
    txt = head.decode(enc if enc != "utf-8-sig" else "utf-8", "ignore")[:5000]
    return enc, max([",", ";", "\t", "|"], key=txt.count)


def aggregate_iris(paths: list[Path], keys: dict, years=YEARS, chunksize: int = 400_000) -> tuple[pd.DataFrame, list[str]]:
    """Requests per barri, day, type and area, reading each yearly file in chunks and only the needed columns."""
    rep, parts = [], []
    for p in paths:
        enc, sep = _sniff(p)
        cols = list(pd.read_csv(p, sep=sep, encoding=enc, nrows=0).columns)
        use = [c for c in cols if c.strip().upper() in IRIS_COLS]
        rep.append(f"IRIS {Path(p).name}: encoding {enc}, separator '{sep}'; columns {cols}")
        n_rows, kept = 0, 0
        diag = {"barri": 0, "date": 0, "year": 0, "sample": []}
        for df in pd.read_csv(p, sep=sep, encoding=enc, usecols=use, dtype=str, keep_default_na=False, chunksize=chunksize):
            n_rows += len(df)
            bc = _col(df, "CODI_BARRI", "BARRI_CODI", "CODI BARRI") or _col(df, "BARRI", "NOM_BARRI")
            if _col(df, "DATA_ALTA", "DATA ALTA"):
                day = pd.to_datetime(df[_col(df, "DATA_ALTA", "DATA ALTA")], errors="coerce", dayfirst=True)
            elif _col(df, "ANY_DATA_ALTA") and _col(df, "MES_DATA_ALTA") and _col(df, "DIA_DATA_ALTA"):
                day = pd.to_datetime(dict(year=pd.to_numeric(df[_col(df, "ANY_DATA_ALTA")], errors="coerce"),
                                          month=pd.to_numeric(df[_col(df, "MES_DATA_ALTA")], errors="coerce"),
                                          day=pd.to_numeric(df[_col(df, "DIA_DATA_ALTA")], errors="coerce")), errors="coerce")
            else:
                day = None
            if bc is None or day is None:
                rep.append(f"  NOT USED: no barri column ({bc}) or no registration date found")
                break
            tipus, area, elem = _col(df, "TIPUS", "TIPUS_PETICIO"), _col(df, "AREA", "AMBIT", "TEMA"), _col(df, "ELEMENT")
            out = pd.DataFrame({"day": day.dt.strftime("%Y-%m-%d"), "barri": to_code(df[bc], keys),
                                "type": df[tipus].str.strip() if tipus else "", "area": df[area].str.strip() if area else "",
                                "element": df[elem].str.strip() if elem else ""})
            ok = out["barri"].notna() & day.dt.year.isin(years)
            kept += int(ok.sum())
            diag["barri"] += int(out["barri"].notna().sum())
            diag["date"] += int(day.notna().sum())
            diag["year"] += int(day.dt.year.isin(years).sum())
            if not diag["sample"]:
                diag["sample"] = df[bc].head(5).tolist()
            parts.append(out[ok].groupby(["day", "barri", "type", "area", "element"]).size().rename("requests").reset_index())
        else:
            rep.append(f"  barri from '{bc}', type from '{tipus}', area from '{area}': {kept} of {n_rows} rows "
                       f"({kept / max(n_rows, 1):.1%}) matched a barri and one of the years {list(years)}")
            rep.append(f"  diagnostics: barri code found {diag['barri'] / max(n_rows, 1):.1%}, valid date "
                       f"{diag['date'] / max(n_rows, 1):.1%}, year in range {diag['year'] / max(n_rows, 1):.1%}; "
                       f"first barri values {diag['sample']}")
    if not parts:
        return pd.DataFrame(columns=["day", "barri", "type", "area", "element", "requests"]), rep
    t = pd.concat(parts).groupby(["day", "barri", "type", "area", "element"])["requests"].sum().reset_index()
    return t.sort_values(["day", "barri"]), rep


def aggregate_hut(path: Path, keys: dict) -> tuple[pd.DataFrame, list[str]]:
    df = read_any(path)
    rep = [f"HUT {path.name}: {len(df)} rows; columns {list(df.columns)}"]
    bc = _col(df, "CODI_BARRI", "BARRI_CODI") or _col(df, "BARRI", "NOM_BARRI")
    pl = _col(df, "NUMERO_PLACES", "PLACES", "N_PLACES")
    if bc is None:
        rep.append("  NOT USED: no barri column")
        return pd.DataFrame(columns=["barri", "hut_licences", "hut_places"]), rep
    d = pd.DataFrame({"barri": to_code(df[bc], keys), "places": pd.to_numeric(df[pl], errors="coerce") if pl else np.nan})
    rep.append(f"  barri from '{bc}', places from '{pl}': {d['barri'].notna().mean():.1%} matched")
    t = d.dropna(subset=["barri"]).groupby("barri").agg(hut_licences=("barri", "size"), hut_places=("places", "sum")).reset_index()
    return t, rep


SKIP_FIELDS = {"fid", "objectid", "id", "shape_area", "shape_length", "shape_leng", "area", "perimeter", "perimetre"}


def raw_files(key: str, patterns=("*",)) -> list[Path]:
    """Files for a source from data/open_raw/<key>/ and data/public/open/raw/<key>/."""
    out = []
    for base in (RAW, RAW_SMALL):
        d = base / key
        if d.exists():
            for pat in patterns:
                out += [f for f in d.glob(pat) if f.is_file()]
    return sorted(set(out))


def aggregate_zones(path: Path, barris_geo: Path, key: str) -> tuple[pd.DataFrame, list[str]]:
    """Per barri, from every layer of a GPKG (long format: barri, source, layer, field, kind, cls, value):
      polygons:  kind 'share'    share of the barri's area in each class of a categorical field
                 kind 'mean'     area-weighted mean of each numeric field over the part of the barri the layer covers
                 kind 'coverage' share of the barri's area covered by the layer at all
      points:    kind 'count'    points per barri (and per class of a categorical field)"""
    import geopandas as gpd
    path = Path(path)
    rep = []
    try:
        import pyogrio
        layers = [l[0] for l in pyogrio.list_layers(path)]
    except Exception:                                           # noqa: BLE001
        layers = [None]
    b = gpd.read_file(barris_geo)
    b["barri"] = b["BARRI"].astype(str).str.zfill(2)
    b = b[["barri", "geometry"]].to_crs(25831)
    b["barea"] = b.area
    rows = []
    for layer in layers:
        z = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
        if z.crs is None:
            z = z.set_crs(25831)
        z = z.to_crs(25831)
        fields = [c for c in z.columns if c != "geometry" and c.lower() not in SKIP_FIELDS]
        # categorical: text with 2-12 values, or integer codes with 2-12 values (e.g. gridcode = intensity class)
        cats = [c for c in fields if 1 < z[c].nunique() <= 12 and (pd.api.types.is_string_dtype(z[c]) or z[c].dtype == object
                                                                      or pd.api.types.is_integer_dtype(z[c]))]
        nums = [c for c in fields if c not in cats and pd.api.types.is_numeric_dtype(z[c]) and z[c].nunique() > 1]
        gtype = str(z.geom_type.mode().iat[0]) if len(z) else ""
        rep.append(f"{key} {path.name} layer {layer}: {len(z)} {gtype} features; fields {fields}; categorical {cats}; numeric {nums}")
        lname = layer or ""
        if "Point" in gtype:
            j = gpd.sjoin(z, b[["barri", "geometry"]], how="inner", predicate="within")
            for bb, n in j.groupby("barri").size().items():
                rows.append({"barri": bb, "layer": lname, "field": "", "kind": "count", "cls": "", "value": float(n)})
            for c in cats[:1]:
                for (bb, cl), n in j.groupby(["barri", c]).size().items():
                    rows.append({"barri": bb, "layer": lname, "field": c, "kind": "count", "cls": str(cl), "value": float(n)})
            continue
        z = z[z.geometry.notna() & ~z.geometry.is_empty].copy()
        z["_k"] = range(len(z))
        inter = gpd.overlay(b, z[["_k", "geometry"] + cats + nums], how="intersection", keep_geom_type=False)
        if inter.empty:
            continue
        inter["a"] = inter.area
        inter["share"] = inter["a"] / inter["barea"]
        for bb, g in inter.groupby("barri"):
            rows.append({"barri": bb, "layer": lname, "field": "", "kind": "coverage", "cls": "", "value": min(1.0, g["share"].sum())})
            for c in nums:
                v = g[[c, "a"]].dropna()
                if len(v) and v["a"].sum() > 0:
                    rows.append({"barri": bb, "layer": lname, "field": c, "kind": "mean", "cls": "",
                                 "value": float((v[c] * v["a"]).sum() / v["a"].sum())})
            for c in cats:
                for cl, sh in g.groupby(c)["share"].sum().items():
                    rows.append({"barri": bb, "layer": lname, "field": c, "kind": "share", "cls": str(cl), "value": min(1.0, sh)})
    t = pd.DataFrame(rows, columns=["barri", "layer", "field", "kind", "cls", "value"])
    t.insert(1, "source", key)
    t["value"] = t["value"].round(4)
    return t, rep


def aggregate_poi(path: Path, keys: dict) -> tuple[pd.DataFrame, list[str]]:
    """Points of interest per barri (and per category) from the Open Data BCN cultural interest points CSV."""
    df = read_any(path)
    rep = [f"POI {Path(path).name}: {len(df)} rows; columns {list(df.columns)[:25]}"]
    bc = _col(df, "addresses_neighborhood_id", "CODI_BARRI", "neighborhood_id") or _col(df, "addresses_neighborhood_name", "BARRI")
    cat = _col(df, "secondary_filters_name", "values_category", "CATEGORIA", "category")
    if bc is None:
        rep.append("  NOT USED: no barri column")
        return pd.DataFrame(columns=["barri", "category", "points"]), rep
    d = pd.DataFrame({"barri": to_code(df[bc], keys), "category": df[cat].str.strip() if cat else "all"})
    rep.append(f"  barri from '{bc}', category from '{cat}': {d['barri'].notna().mean():.1%} matched")
    d = d.dropna(subset=["barri"])
    t = pd.concat([d.groupby("barri").size().rename("points").reset_index().assign(category="all"),
                   d.groupby(["barri", "category"]).size().rename("points").reset_index()])
    return t[["barri", "category", "points"]], rep


def license_class(v: str) -> str:
    s = str(v or "").strip().lower()
    if not s or s in ("nan", "none"):
        return "no licence number"
    if "exempt" in s or "exento" in s or "exempt" in s:
        return "exempt"
    if "pending" in s or "pendiente" in s:
        return "pending"
    return "licence number"


def aggregate_airbnb(listings: Path, reviews: Path | None, keys: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    df = read_any(listings)
    rep = [f"Airbnb {listings.name}: {len(df)} listings; columns include {[c for c in df.columns if c in ('neighbourhood_cleansed', 'room_type', 'license', 'availability_365', 'estimated_occupancy_l365d', 'number_of_reviews_ltm')]}"]
    nb = _col(df, "neighbourhood_cleansed", "neighbourhood")
    if nb is None:
        rep.append("  NOT USED: no neighbourhood column")
        return pd.DataFrame(), pd.DataFrame(), rep
    d = pd.DataFrame({"barri": to_code(df[nb], keys), "id": df[_col(df, "id")],
                      "room": df[_col(df, "room_type")] if _col(df, "room_type") else "",
                      "lic": df[_col(df, "license")].map(license_class) if _col(df, "license") else "unknown",
                      "avail": pd.to_numeric(df[_col(df, "availability_365")], errors="coerce") if _col(df, "availability_365") else np.nan,
                      "rev_ltm": pd.to_numeric(df[_col(df, "number_of_reviews_ltm")], errors="coerce") if _col(df, "number_of_reviews_ltm") else np.nan})
    rep.append(f"  barri from '{nb}': {d['barri'].notna().mean():.1%} matched; unmatched names: "
               f"{sorted(set(df.loc[d['barri'].isna(), nb]))[:10]}")
    d = d.dropna(subset=["barri"])
    t = d.groupby("barri").agg(listings=("id", "size"),
                               entire_home=("room", lambda s: int((s == "Entire home/apt").sum())),
                               licence_number=("lic", lambda s: int((s == "licence number").sum())),
                               no_licence_number=("lic", lambda s: int((s == "no licence number").sum())),
                               exempt=("lic", lambda s: int((s == "exempt").sum())),
                               available_180d_plus=("avail", lambda s: int((s >= 180).sum())),
                               reviews_last_12m=("rev_ltm", "sum")).reset_index()
    months = pd.DataFrame()
    if reviews is not None and Path(reviews).exists():
        r = read_any(reviews)
        rep.append(f"Airbnb {Path(reviews).name}: {len(r)} reviews; columns {list(r.columns)[:6]}")
        lid, dt = _col(r, "listing_id"), _col(r, "date")
        if lid and dt:
            m = r[[lid, dt]].rename(columns={lid: "id", dt: "date"}).merge(d[["id", "barri"]], on="id", how="inner")
            m["month"] = pd.to_datetime(m["date"], errors="coerce").dt.strftime("%Y-%m")
            months = m.dropna(subset=["month"]).groupby(["barri", "month"]).size().rename("reviews").reset_index()
            months = months[months["month"] >= "2022-01"]
            rep.append(f"  reviews matched to a barri: {len(m)} of {len(r)}")
    return t, months, rep


def _snapshot(path: Path) -> str:
    m = re.match(r"(\d{4}-\d{2}-\d{2})", Path(path).name)
    return m.group(1) if m else ""


def listing_barri(listings: Path, keys: dict) -> pd.Series:
    """listing id -> barri code, from one snapshot's listings file."""
    df = read_any(listings)
    nb, lid = _col(df, "neighbourhood_cleansed", "neighbourhood"), _col(df, "id")
    if nb is None or lid is None:
        return pd.Series(dtype=str)
    s = pd.Series(to_code(df[nb], keys).to_numpy(), index=df[lid].astype(str).to_numpy())
    return s.dropna()


def aggregate_airbnb_calendar(calendar: Path, listings: Path, keys: dict, chunk: int = 2_000_000) -> tuple[pd.DataFrame, list[str]]:
    """Per (snapshot, future day, barri): listings in the calendar and the share of them NOT available that night
    (booked or blocked by the host). Known on the snapshot date, so it can be a forward-looking signal: the share of
    nights already taken in a barri weeks before a peak. Only listing counts and shares (public data, CC BY 4.0)."""
    lb = listing_barri(listings, keys)
    snap = _snapshot(calendar)
    parts, n = [], 0
    for c in pd.read_csv(calendar, usecols=lambda x: x in ("listing_id", "date", "available"), dtype=str, chunksize=chunk):
        n += len(c)
        c["barri"] = c["listing_id"].map(lb)
        c = c.dropna(subset=["barri"])
        c["taken"] = c["available"].str.lower().isin(["f", "false", "0"])
        parts.append(c.groupby(["date", "barri"]).agg(listings=("taken", "size"), taken=("taken", "sum")))
    rep = [f"Airbnb calendar {Path(calendar).name}: {n} listing-nights, {len(lb)} listings with a barri"]
    if not parts:
        return pd.DataFrame(), rep
    g = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()
    g["unavailable_share"] = (g["taken"] / g["listings"]).round(4)
    g.insert(0, "snapshot", snap)
    g = g.rename(columns={"date": "day"})[["snapshot", "day", "barri", "listings", "unavailable_share"]]
    rep.append(f"  days {g['day'].min()} to {g['day'].max()}, {g['barri'].nunique()} barris")
    return g, rep


def step_aggregate(years=YEARS):
    import spillover as sp
    pop = sp.load_population(ROOT / "data" / "public" / "Padro_population_by_neighbourhood_2023_2025.csv")
    keys = name_codes(pop)
    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    iris = raw_files("iris", ("*.csv", "*.CSV"))
    if iris:
        t, rep = aggregate_iris(iris, keys, years)
        report += rep
        t.to_csv(OUT / "iris_barri_day.csv.gz", index=False, compression="gzip")
        report.append(f"-> iris_barri_day.csv.gz: {len(t)} rows, {t['requests'].sum() if len(t) else 0} requests, "
                      f"{t['barri'].nunique() if len(t) else 0} barris, days {t['day'].min() if len(t) else '-'} to {t['day'].max() if len(t) else '-'}")
    hut = raw_files("hut", ("*.csv",))
    if hut:
        t, rep = aggregate_hut(hut[-1], keys)
        report += rep
        t.to_csv(OUT / "hut_barri.csv", index=False)
        report.append(f"-> hut_barri.csv: {len(t)} barris, {int(t['hut_licences'].sum()) if len(t) else 0} licences")
    zones = []
    for key in ("intensity", "effects", "hut_density", "peuat", "green"):
        for f in raw_files(key):
            if f.suffix.lower() in (".gpkg", ".zip"):
                try:
                    t, rep = aggregate_zones(f, ROOT / "data" / "public" / "barris.geojson", key)
                    report += rep
                    zones.append(t)
                except Exception as e:                          # noqa: BLE001
                    report.append(f"{key} {f.name}: could not read ({e})")
    if zones:
        z = pd.concat(zones)
        z.to_csv(OUT / "tourism_zones_barri.csv", index=False)
        report.append(f"-> tourism_zones_barri.csv: {len(z)} rows ({', '.join(sorted(z['source'].unique()))})")
    poi = raw_files("poi", ("*.csv",))
    if poi:
        t, rep = aggregate_poi(poi[-1], keys)
        report += rep
        t.to_csv(OUT / "poi_barri.csv", index=False)
        report.append(f"-> poi_barri.csv: {t['barri'].nunique()} barris")
    ab = RAW / "airbnb"
    lst = sorted(ab.glob("*listings.csv*")) if ab.exists() else []
    if lst:
        rv = sorted(ab.glob("*reviews.csv*"))
        snaps = []
        for i, f in enumerate(lst):                              # every snapshot: supply and licences over time
            t, m, rep = aggregate_airbnb(f, rv[-1] if (rv and i == len(lst) - 1) else None, keys)
            report += rep
            if len(t):
                snaps.append(t.assign(snapshot=_snapshot(f)))
            if len(m):                                           # reviews history from the latest snapshot
                m.to_csv(OUT / "airbnb_reviews_barri_month.csv", index=False)
                report.append(f"-> airbnb_reviews_barri_month.csv: {len(m)} rows, months {m['month'].min()} to {m['month'].max()}")
        if snaps:
            t = pd.concat(snaps, ignore_index=True)
            t.to_csv(OUT / "airbnb_barri.csv", index=False)
            report.append(f"-> airbnb_barri.csv: {t['snapshot'].nunique()} snapshots, {t['barri'].nunique()} barris")
        cals = []
        for cf in sorted(ab.glob("*calendar.csv*")):
            same = [f for f in lst if _snapshot(f) == _snapshot(cf)]
            if not same:
                report.append(f"Airbnb calendar {cf.name}: NOT USED, no listings file of the same snapshot date")
                continue
            g, rep = aggregate_airbnb_calendar(cf, same[0], keys)
            report += rep
            if len(g):
                cals.append(g)
        if cals:
            g = pd.concat(cals, ignore_index=True)
            g.to_csv(OUT / "airbnb_calendar_barri_day.csv.gz", index=False, compression="gzip")
            report.append(f"-> airbnb_calendar_barri_day.csv.gz: {g['snapshot'].nunique()} snapshots, {len(g)} rows")
    (OUT / "open_data_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    log("\n".join(report) if report else "Nothing to aggregate: run --step download first.")
    log(f"\nReport: {OUT / 'open_data_report.txt'} (paste it back if any source says NOT USED)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=("list", "download", "aggregate", "all"), default="all")
    ap.add_argument("--years", nargs="*", type=int, default=list(YEARS))
    a = ap.parse_args()
    if a.step in ("list", "all"):
        step_list()
    if a.step in ("download", "all"):
        step_download(a.years)
    if a.step in ("aggregate", "all"):
        step_aggregate(a.years)


if __name__ == "__main__":
    main()
