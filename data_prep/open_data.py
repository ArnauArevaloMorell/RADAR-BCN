"""RADAR-BCN | Open data: download public datasets and reduce them to small per-barri tables.

    python -m data_prep.open_data --step list          # what the portals offer (no downloads)
    python -m data_prep.open_data --step download      # raw files -> data/open_raw/   (gitignored, can be large)
    python -m data_prep.open_data --step aggregate     # per-barri tables -> data/public/open/   (small, public, commit them)
    python -m data_prep.open_data                      # all three

Source: Ajuntament de Barcelona, Open Data BCN (CC BY 4.0): IRIS citizen requests, one CSV per year. Used by
impact/run.py (do complaints follow the crowds?).

Only per-barri aggregates are written to data/public/open/: no addresses, coordinates, names or free text.
The script prints the columns it found in every file; if a column is not recognised it says so and stops that source.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

from shared import codes as C

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "open_raw"                       # large downloads (IRIS): gitignored
OUT = ROOT / "data" / "public" / "open"
CKAN = "https://opendata-ajuntament.barcelona.cat/data/api/3/action/package_show?id="
UA = {"User-Agent": "RADAR-BCN open-data fetcher (research)"}
YEARS = (2023, 2024, 2025, 2026)       # 2026: IRIS after the Telefonica data, to check the sealed forecasts
DATASETS = {
    "iris": "iris",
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
    return []


def step_list():
    for key, ds in DATASETS.items():
        try:
            res = ckan_resources(ds)
            log(f"[{key}] {ds}: {len(res)} resources")
            for r in res:
                log(f"    {r['format']:6s} {r['name']}")
        except Exception as e:                                  # noqa: BLE001
            log(f"[{key}] {ds}: could not read the portal ({e})")


def step_download(years=YEARS):
    for key, ds in DATASETS.items():
        try:
            for r in pick_resources(key, ckan_resources(ds), years):
                ext = Path(r["url"].split("?")[0]).suffix or "." + r["format"]
                name = re.sub(r"[^\w.-]+", "_", r["name"] or Path(r["url"]).name)
                _save(r["url"], RAW / key / (name if name.endswith(ext) else name + ext))
        except Exception as e:                                  # noqa: BLE001
            log(f"[{key}] download failed: {e}")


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


def raw_files(key: str, patterns=("*",)) -> list[Path]:
    """Files for a source from data/open_raw/<key>/ and data/public/open/raw/<key>/."""
    out = []
    for base in (RAW,):
        d = base / key
        if d.exists():
            for pat in patterns:
                out += [f for f in d.glob(pat) if f.is_file()]
    return sorted(set(out))


def step_aggregate(years=YEARS):
    from shared import barris as sp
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
