"""RADAR-BCN | WBS 1.5.4 | Risk map: Barcelona's 73 barris coloured by emerging-touristification risk.

Risk levels (a team decision, not in the Work Plan - change `CUTS` to change it):
  among the barris that have an index and are NOT already saturated, ranked by index:
     top 10% -> Very high | next 15% -> High | next 25% -> Moderate | the rest -> Low
  plus two states that are not risk levels:  Already saturated (in the saturated set S)  and  Not rated
  (too few residents, too many suppressed segments, or too few months).
So the map answers the Charter question - "which barris are on track to saturate?" - and does not repaint
Ciutat Vella as the highest "risk": it is already there.

Geometry: Open Data BCN publishes the barri boundaries (GeoJSON/shapefile/GeoPackage); the file is public and not
shipped here.  `load_geometry` finds the barri-code column by its usual names and refuses anything that does not
yield exactly 73 distinct codes 1..73.  `fake_geometry` draws a 9x9 grid so the code can be tested and the notebook
run without the file; a grid is a schematic, not a map, and the title says so.

Static PNG on purpose: risk R4 names static maps as the fallback to an interactive dashboard (WBS 1.5.5).
"""
from __future__ import annotations

from typing import Iterable, Optional

import textwrap

import numpy as np
import pandas as pd

LEVELS = ["Very high", "High", "Moderate", "Low"]
CUTS = (0.10, 0.25, 0.50)                        # cumulative shares of the ranked barris: top 10%, next 15%, next 25%
SATURATED, NOT_RATED = "Already saturated", "Not rated"
ORDER = LEVELS + [SATURATED, NOT_RATED]
# ordinal ramp from the sequential blue (steps 700, 550, 400, 250), neutrals for the two non-risk states
COLORS = {"Very high": "#0d366b", "High": "#1c5cab", "Moderate": "#3987e5", "Low": "#86b6ef",
          SATURATED: "#898781", NOT_RATED: "#e1e0d9"}
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
CODE_COLS = ("barri", "codi_barri", "cod_barri", "c_barri", "codbarri", "barri_codi", "barrio", "cod_barrio", "codi_barri_txt")
NAME_COLS = ("nom", "nom_barri", "nombre", "name", "nom_barri_txt")


def risk_levels(index: pd.DataFrame, cuts=CUTS, eligible_col: str = "eti_eligible",
                saturated_col: str = "is_saturated", score_col: str = "eti") -> pd.Series:
    """Risk level of every barri in `index` (eti.composite output), as an ordered categorical over ORDER."""
    level = pd.Series(NOT_RATED, index=index.index, dtype=object)
    sat = index[saturated_col].fillna(False).astype(bool)
    level[sat] = SATURATED
    rated = index[eligible_col].fillna(False).astype(bool) & ~sat
    s = index.loc[rated, score_col]
    if len(s):
        share = s.rank(ascending=False, method="first") / len(s)       # 1/n .. 1
        edges = np.asarray(cuts)                                       # already cumulative: 10%, 25%, 50%
        lv = np.select([share <= edges[0], share <= edges[1], share <= edges[2]], LEVELS[:3], default=LEVELS[3])
        level[s.index] = lv
    return pd.Series(pd.Categorical(level, categories=ORDER, ordered=True), index=index.index, name="risk_level")


# --------------------------------------------------------------------------- geometry
def _find(cols: dict, candidates) -> Optional[str]:
    for c in candidates:
        if c in cols:
            return cols[c]
    return None


def load_geometry(path, code_col: Optional[str] = None, name_col: Optional[str] = None):
    """Barri boundaries -> GeoDataFrame indexed by '01'..'73' with columns name, geometry (EPSG:25831)."""
    import geopandas as gpd
    g = gpd.read_file(path)
    cols = {c.lower(): c for c in g.columns if c != "geometry"}
    cc = code_col or _find(cols, CODE_COLS)
    tried = [cc] if cc else []
    if cc is None:
        raise ValueError(f"no barri-code column found; columns are {list(g.columns)}. Pass code_col=.")
    codes = pd.to_numeric(g[cc], errors="coerce")
    if codes.notna().sum() == 0 or codes.nunique() != 73 or not set(codes.dropna().astype(int)) == set(range(1, 74)):
        raise ValueError(f"column {cc!r} does not hold exactly the 73 barri numbers 1..73 "
                         f"({codes.nunique()} distinct values; columns: {list(g.columns)}). Pass code_col=.")
    g = g.assign(neighbourhood_code=codes.astype(int).map("{:02d}".format))
    nc = name_col or _find(cols, NAME_COLS)
    g["name"] = g[nc].astype(str) if nc else g["neighbourhood_code"]
    if g.crs is None:                                              # guess from the coordinate range
        minx, miny, maxx, maxy = g.total_bounds
        g = g.set_crs(4326 if max(abs(minx), abs(maxx)) <= 180 else 25831)
    g = g.to_crs(25831)
    d = g.dissolve(by="neighbourhood_code", aggfunc={"name": "first"})   # one row per barri (multi-part safe)
    return d[["name", "geometry"]].sort_index()


def fake_geometry(names: Optional[pd.Series] = None):
    """73 squares on a 9x9 grid in EPSG:25831, columns name + geometry, index '01'..'73'. A SCHEMATIC, not a map."""
    import geopandas as gpd
    from shapely.geometry import box
    rows = []
    for i in range(73):
        r, c = divmod(i, 9)
        code = f"{i + 1:02d}"
        rows.append({"neighbourhood_code": code, "name": (names.get(code, code) if names is not None else code),
                     "geometry": box(c * 1000, (8 - r) * 1000, (c + 1) * 1000, (9 - r) * 1000)})
    return gpd.GeoDataFrame(rows, crs=25831).set_index("neighbourhood_code")


# --------------------------------------------------------------------------- drawing
def draw(geo, levels: pd.Series, title: str, subtitle: Optional[str] = None, label: Iterable[str] = (),
         schematic: bool = False, figsize=(9.2, 6.2), wrap: int = 10):
    """Static choropleth. `label` = barri codes to name on the map (keep it to ~5, the rest are in the table)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import matplotlib.patheffects as pe
    g = geo.join(levels.rename("risk_level"), how="left")
    g["risk_level"] = g["risk_level"].astype(object).fillna(NOT_RATED)
    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    for lvl in ORDER:
        part = g[g["risk_level"] == lvl]
        if len(part):
            part.plot(ax=ax, color=COLORS[lvl], edgecolor=SURFACE, linewidth=0.9,
                      hatch="////" if lvl == NOT_RATED else None)
    for code in label:
        if code in g.index:
            c = g.loc[code, "geometry"].representative_point()
            ax.annotate(textwrap.fill(str(g.loc[code, "name"]), wrap), (c.x, c.y), ha="center", va="center",
                        fontsize=6.8, color=INK,
                        path_effects=[pe.withStroke(linewidth=2.4, foreground=SURFACE)])
    ax.set_axis_off(); ax.set_aspect("equal")
    counts = g["risk_level"].value_counts()
    handles = [Patch(facecolor=COLORS[l], edgecolor=SURFACE, label=f"{l} ({int(counts.get(l, 0))})",
                     hatch="////" if l == NOT_RATED else None) for l in ORDER]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=INK2, loc="center left", bbox_to_anchor=(1.01, 0.5),
              title="Risk level", title_fontsize=9, alignment="left")
    ax.set_title(title + ("\nSCHEMATIC GRID, not real geometry" if schematic else ""), loc="left", color=INK,
                 fontsize=11, pad=10)
    if subtitle:
        ax.text(0, 1.0, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    fig.tight_layout()
    return fig
