"""Create static charts from ``event_impact.py`` outputs.

Run from the repository root:
    python visualize_event_impact.py

Figures are written to ``outputs/real/events/figures/``. Visitor counts are
not summed across neighbourhoods because the source measure is not additive
across barris; event summaries use medians and per-neighbourhood changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import riskmap

VARIANTS = ("all_visitors", "no_regional", "international")
REQUIRED = {
    "date", "barrio", "event_ids", "predicted", "baseline", "predicted_delta_pct",
    "prediction_status", "actual", "actual_completeness", "direct_event_count", "spillover_exposure",
}


def _read_predictions(input_dir: Path, variant: str) -> pd.DataFrame:
    path = input_dir / f"event_predictions_{variant}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing predictions file: {path}")
    frame = pd.read_csv(path, dtype={"barrio": str})
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["barrio"] = frame["barrio"].astype(str).str.zfill(2)
    numeric = ["predicted", "baseline", "predicted_delta_pct", "actual", "actual_completeness",
               "direct_event_count", "spillover_exposure"]
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def _neighbourhood_names(codemap_path: Path | None) -> dict[str, str]:
    if codemap_path is None or not codemap_path.exists():
        return {}
    table = pd.read_csv(codemap_path, dtype=str).dropna(subset=["official", "name"])
    return {str(code).zfill(2): str(name) for code, name in zip(table["official"], table["name"])}


def _short_name(name: str, limit: int = 16) -> str:
    value = re.sub(r"^(el|la|l'|les|els)\s+", "", str(name).strip(), flags=re.IGNORECASE)
    return value if len(value) <= limit else value[:limit - 1] + "…"


def _save_heatmap(frame: pd.DataFrame, variant: str, out_dir: Path,
                  names: dict[str, str], max_rows: int) -> Path:
    data = frame[frame["event_ids"].fillna("").astype(str).str.strip().ne("")].copy()
    table = data.groupby(["event_ids", "barrio"], observed=True)["predicted_delta_pct"].median().unstack("barrio")
    if table.empty:
        raise ValueError(f"No event rows available for the {variant} heatmap")
    table = table.reindex(columns=sorted(table.columns, key=lambda code: int(code)))
    order = table.abs().median(axis=1).sort_values(ascending=False).index
    table = table.loc[order].head(max_rows)
    vals = table.to_numpy(dtype=float)
    finite = np.abs(vals[np.isfinite(vals)])
    limit = max(20.0, float(np.nanpercentile(finite, 95))) if len(finite) else 20.0
    shown = np.ma.masked_invalid(np.clip(vals, -limit, limit))

    width = max(19.0, 0.25 * len(table.columns))
    height = max(9.0, 0.34 * len(table.index))
    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(shown, aspect="auto", interpolation="nearest", cmap="RdBu_r",
                   vmin=-limit, vmax=limit)
    labels = [f"{code} {_short_name(names.get(code, code), 12)}" for code in table.columns]
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=90, fontsize=6)
    ax.set_yticks(np.arange(len(table.index)), labels=table.index, fontsize=7)
    ax.set_xlabel("Neighbourhood code and name")
    ax.set_ylabel("Event ID or overlapping event IDs")
    ax.set_title(f"{variant}: median predicted change by event period and neighbourhood\n"
                 f"Colour scale clipped at ±{limit:.0f}%")
    fig.colorbar(im, ax=ax, label="Predicted change vs ordinary-day baseline (%)", pad=0.01)
    fig.tight_layout()
    path = out_dir / f"impact_heatmap_{variant}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_event_maps(frame: pd.DataFrame, variant: str, out_dir: Path,
                     geojson_path: Path, max_events: int | None = None,
                     event_catalog_path: Path | None = None,
                     metric: str = "predicted_delta_pct", scale_limit: float | None = None,
                     min_completeness: float = 0.6) -> Path:
    """Draw one choropleth per event edition for predicted, observed, or error impact."""
    geo = riskmap.load_geometry(geojson_path)
    data = frame[frame["event_ids"].fillna("").astype(str).str.strip().ne("")].copy()
    if data.empty:
        raise ValueError(f"No event rows available for the {variant} map")
    if metric == "actual_delta_pct":
        data = data.loc[data["actual"].notna() & data["baseline"].gt(0) &
                        data["actual_completeness"].ge(min_completeness)].copy()
        data["map_value"] = (data["actual"] - data["baseline"]) / data["baseline"] * 100
        output_suffix = "actual"
        scale_label = "Observed change vs ordinary-day baseline (%)"
        map_title = "observed impact"
    elif metric == "prediction_error_pct":
        data = data.loc[data["actual"].notna() & data["baseline"].gt(0) &
                        data["actual_completeness"].ge(min_completeness)].copy()
        actual_delta = (data["actual"] - data["baseline"]) / data["baseline"] * 100
        data["map_value"] = actual_delta - data["predicted_delta_pct"]
        output_suffix = "prediction_error"
        scale_label = "Observed minus predicted change (percentage points)"
        map_title = "prediction error (observed − predicted)"
    else:
        data["map_value"] = data[metric]
        output_suffix = ""
        scale_label = "Predicted change vs ordinary-day baseline (%)"
        map_title = "predicted impact"
    if data.empty:
        raise ValueError(f"No actual rows meet the completeness filter for {variant}")
    # event_ids and event_names are parallel " | "-separated values. Expand
    # them so an overlapping date contributes to each edition separately,
    # instead of creating a synthetic combined-event map.
    records = []
    for row in data.itertuples(index=False):
        ids = [value.strip() for value in str(row.event_ids).split("|") if value.strip()]
        names = [value.strip() for value in str(getattr(row, "event_names", "")).split("|")]
        for i, event_id in enumerate(ids):
            records.append({
                "event_key": event_id,
                "event_name": names[i] if i < len(names) and names[i] else event_id,
                "barrio": row.barrio,
                "impact": row.map_value,
                "event_neighbourhoods": row.event_neighbourhoods,
            })
    expanded = pd.DataFrame.from_records(records)
    grouped = expanded.groupby(["event_key", "barrio"], observed=True).agg(
        impact=("impact", "median"),
        event_name=("event_name", "first"),
        event_neighbourhoods=("event_neighbourhoods", "first"),
    ).reset_index()
    venue_neighbourhoods = {}
    if event_catalog_path is not None and event_catalog_path.exists():
        catalog = pd.read_csv(event_catalog_path, dtype=str)
        if {"event_id", "neighbourhood_name"}.issubset(catalog.columns):
            for event_id, rows in catalog.groupby("event_id", dropna=True):
                names = []
                for value in rows["neighbourhood_name"].dropna():
                    names.extend(part.strip() for part in re.split(r"\s*[;|]\s*", value) if part.strip())
                venue_neighbourhoods[str(event_id)] = list(dict.fromkeys(names))
    order = (grouped.groupby("event_key")["impact"].apply(lambda s: s.abs().median())
             .sort_values(ascending=False).index)
    if max_events is not None:
        order = order[:max_events]
    grouped = grouped[grouped["event_key"].isin(order)]
    cols = 4
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.35, rows * 2.65),
                             squeeze=False, constrained_layout=True)
    values = grouped["impact"].to_numpy(dtype=float)
    finite = np.abs(values[np.isfinite(values)])
    # Use one scale for predicted, observed, and error maps so their colours compare.
    limit = scale_limit if scale_limit is not None else (
        max(50.0, float(np.nanpercentile(finite, 95))) if len(finite) else 50.0)
    for ax, key in zip(axes.flat, order):
        part = grouped[grouped["event_key"].eq(key)]
        vals = part.set_index("barrio")["impact"]
        plotdata = geo.join(vals.rename("impact"), how="left")
        plotdata.plot(column="impact", ax=ax, cmap="RdYlBu_r", vmin=-limit, vmax=limit,
                      edgecolor="white", linewidth=0.25, missing_kwds={"color": "#e5e5e5"})
        epicentres = venue_neighbourhoods.get(str(key))
        if epicentres is None:
            epicentres = re.split(r"\s*[;|]\s*", str(part["event_neighbourhoods"].iloc[0] or ""))
        for name in epicentres:
            hit = geo[geo["name"].str.casefold().eq(name.strip().casefold())]
            if not hit.empty:
                point = hit.geometry.representative_point().iloc[0]
                ax.scatter(point.x, point.y, marker="*", s=27, c="black", edgecolors="white", linewidths=.35, zorder=5)
        year = re.search(r"(?:^|_)(20\d{2})$", str(key))
        title = str(part["event_name"].iloc[0])
        if year:
            title = f"{title} ({year.group(1)})"
        ax.set_title(title, fontsize=8, fontweight="bold", pad=4)
        ax.set_axis_off(); ax.set_aspect("equal")
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    scalar = ScalarMappable(norm=Normalize(vmin=-limit, vmax=limit), cmap="RdYlBu_r")
    fig.colorbar(scalar, ax=list(axes.flat), shrink=.7, pad=.01,
                 label="Median predicted change vs ordinary-day baseline (%)")
    unit = "percentage points" if metric == "prediction_error_pct" else "%"
    fig.suptitle(f"{variant}: {map_title} by event edition and Barcelona neighbourhood\n"
                 f"{len(order)} separate event editions; colour scale clipped at ±{limit:.0f} {unit}",
                 fontsize=13, fontweight="bold")
    suffix = f"_{output_suffix}" if output_suffix else ""
    path = out_dir / f"impact_choropleth{suffix}_{variant}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_exposure_plot(frame: pd.DataFrame, variant: str, out_dir: Path) -> Path:
    data = frame.copy()
    direct = data["direct_event_count"].fillna(0).gt(0)
    spill = data["spillover_exposure"].fillna(0).gt(0)
    data["exposure_group"] = np.select(
        [direct, ~direct & spill],
        ["Direct event neighbourhood", "Mobility-linked spillover"],
        default="No mapped local exposure",
    )
    labels = ["Direct event neighbourhood", "Mobility-linked spillover", "No mapped local exposure"]
    arrays = []
    for label in labels:
        values = data.loc[data["exposure_group"].eq(label), "predicted_delta_pct"].dropna().to_numpy()
        if len(values):
            low, high = np.nanpercentile(values, [2, 98])
            arrays.append(np.clip(values, low, high))
        else:
            arrays.append(np.array([np.nan]))

    fig, ax = plt.subplots(figsize=(10, 6))
    boxes = ax.boxplot(arrays, tick_labels=labels, showfliers=False, patch_artist=True,
                       medianprops={"color": "black", "linewidth": 1.5})
    for patch, color in zip(boxes["boxes"], ("#d95f02", "#7570b3", "#bdbdbd")):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Predicted change vs baseline (%)")
    ax.set_title(f"{variant}: predicted changes by exposure group\n"
                 "Whiskers use the interquartile range; values clipped at the 2nd/98th percentiles")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / f"impact_by_exposure_{variant}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_backtest_plot(frame: pd.DataFrame, variant: str, out_dir: Path,
                        min_completeness: float) -> Path:
    data = frame.loc[
        frame["prediction_status"].eq("rolling_backtest_day_ahead") &
        frame["actual"].notna() & frame["predicted"].notna() &
        frame["actual_completeness"].ge(min_completeness)
    ].copy()
    fig, ax = plt.subplots(figsize=(7.5, 7))
    if data.empty:
        ax.text(0.5, 0.5, "No rows meet the backtest/completeness filter", ha="center", va="center")
        ax.set_axis_off()
    else:
        x = data["actual"].clip(lower=0).to_numpy() + 1
        y = data["predicted"].clip(lower=0).to_numpy() + 1
        limit = max(10.0, float(np.nanpercentile(np.concatenate([x, y]), 99)))
        ax.scatter(x, y, s=9, alpha=0.15, color="#2b8cbe", edgecolors="none", rasterized=True)
        ax.plot([1, limit], [1, limit], color="#d7301f", linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, limit)
        ax.set_ylim(1, limit)
        ax.set_xlabel("Observed daily visitors + 1 (often a lower bound)")
        ax.set_ylabel("Day-ahead predicted daily visitors + 1")
        ax.set_title(f"{variant}: rolling backtest, n={len(data):,}\n"
                     f"Observed rows with completeness ≥ {min_completeness:.0%}")
        ax.grid(which="both", alpha=0.2)
    fig.tight_layout()
    path = out_dir / f"backtest_actual_vs_predicted_{variant}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_variant_comparison(frames: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    labels = list(frames)
    arrays = [frames[label]["predicted_delta_pct"].dropna().to_numpy() for label in labels]
    fig, ax = plt.subplots(figsize=(9, 6))
    boxes = ax.boxplot(arrays, tick_labels=labels, showfliers=False, patch_artist=True,
                       medianprops={"color": "black", "linewidth": 1.5})
    for patch, color in zip(boxes["boxes"], ("#1b9e77", "#7570b3", "#d95f02")):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Predicted change vs each variant's baseline (%)")
    ax.set_title("Sensitivity to visitor definition\nAll event dates × neighbourhoods; outliers hidden")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "variant_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def create_visualizations(input_dir: Path, out_dir: Path, codemap_path: Path | None = None,
                          variants=VARIANTS, max_heatmap_rows: int = 60,
                          min_completeness: float = 0.6,
                          geojson_path: Path = Path("data/public/barris.geojson"),
                          max_event_maps: int | None = None,
                          event_catalog_path: Path | None = Path("data/public/events_bcn_2023_2025.csv")) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = _neighbourhood_names(codemap_path)
    frames = {variant: _read_predictions(input_dir, variant) for variant in variants}
    generated = []
    for variant, frame in frames.items():
        complete_actual = (frame["actual"].notna() & frame["baseline"].gt(0) &
                           frame["actual_completeness"].ge(min_completeness))
        actual_delta = ((frame.loc[complete_actual, "actual"] - frame.loc[complete_actual, "baseline"]) /
                        frame.loc[complete_actual, "baseline"] * 100)
        scale_values = pd.concat([frame["predicted_delta_pct"], actual_delta]).dropna().abs()
        shared_limit = max(50.0, float(np.nanpercentile(scale_values, 95))) if len(scale_values) else 50.0
        generated.append(_save_heatmap(frame, variant, out_dir, names, max_heatmap_rows))
        generated.append(_save_event_maps(frame, variant, out_dir, geojson_path, max_event_maps,
                                          event_catalog_path, scale_limit=shared_limit,
                                          min_completeness=min_completeness))
        generated.append(_save_event_maps(frame, variant, out_dir, geojson_path, max_event_maps,
                                          event_catalog_path, metric="actual_delta_pct",
                                          scale_limit=shared_limit, min_completeness=min_completeness))
        generated.append(_save_event_maps(frame, variant, out_dir, geojson_path, max_event_maps,
                                          event_catalog_path, metric="prediction_error_pct",
                                          scale_limit=shared_limit, min_completeness=min_completeness))
        generated.append(_save_exposure_plot(frame, variant, out_dir))
        generated.append(_save_backtest_plot(frame, variant, out_dir, min_completeness))
    if len(frames) > 1:
        generated.append(_save_variant_comparison(frames, out_dir))
    return generated


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visualize daily event impact model outputs")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/real/events"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/real/events/figures"))
    parser.add_argument("--codemap", type=Path, default=Path("data/telefonica/mobility_monthly_od_codemap.csv"))
    parser.add_argument("--variant", choices=("all", *VARIANTS), default="all")
    parser.add_argument("--max-heatmap-rows", type=int, default=60)
    parser.add_argument("--min-completeness", type=float, default=0.6)
    parser.add_argument("--geojson", type=Path, default=Path("data/public/barris.geojson"))
    parser.add_argument("--max-event-maps", type=int, default=0,
                        help="Maximum event editions per figure; 0 shows all editions separately")
    args = parser.parse_args(argv)
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    paths = create_visualizations(args.input_dir, args.out_dir, args.codemap,
                                  variants=variants, max_heatmap_rows=args.max_heatmap_rows,
                                  min_completeness=args.min_completeness, geojson_path=args.geojson,
                                  max_event_maps=args.max_event_maps or None)
    print(f"Created {len(paths)} charts in {args.out_dir.resolve()}")
    for path in paths:
        print(path.name)


if __name__ == "__main__":
    main()
