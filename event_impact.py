"""Daily event-impact estimates for Barcelona neighbourhoods.

For each event date and neighbourhood, the model predicts daily unique visitors
as an ordinary-day seasonal baseline plus a ridge-shrunk association with
citywide, direct-venue and mobility-linked event exposure. Historical event
dates are rolled forward: only visitor data strictly before each prediction
date are used to fit it. Dates after the available visitor data use the full
available history. Edition attendance is never a predictor.

Telefónica visitor counts are confidential. Keep generated files under
``outputs/real/`` (gitignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import codes as C
import telefonica_io as T

VARIANTS = ("all_visitors", "no_regional", "international")
class EventNeighbourhoodMappingError(ValueError):
    """Raised when any event neighbourhood cannot be matched to the official code map."""


ORIGINS = {
    "Internacional": "international",
    "Nacional": "national",
    "Regional": "regional",
    "Residente": "resident",
}
EXPECTED_SEGMENTS = {"all_visitors": 5, "no_regional": 4, "international": 2}


def _parse_day(values: pd.Series, explicit: Optional[str] = None) -> pd.Series:
    fmt = T.detect_day_format(values.dropna().astype(str).unique(), explicit)
    s = values.astype(str).str.strip()
    if fmt == "iso":
        return pd.to_datetime(s.str.slice(0, 10), errors="coerce")
    if fmt == "compact":
        return pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    if fmt == "dmy":
        return pd.to_datetime(s, dayfirst=True, errors="coerce")
    return pd.to_datetime(s, format=explicit, errors="coerce")


def load_daily_visitors(source, codemap_path, chunksize: int = 500_000,
                        date_format: Optional[str] = None) -> pd.DataFrame:
    """Load T5 as one row per date × barri, retaining all three visitor variants.

    T5 has disjoint origin/type segments. Suppressed visitor cells remain NaN;
    sums of the observed cells are lower bounds, with segment completeness
    reported alongside each variant. Duplicate source segments are an error.
    """
    cmap = C.load_codemap(codemap_path)
    members = [m for m in T.list_members(source)
               if m.opener is not None and "visitantes_unicos_barrio_date_dt" in m.name.lower()]
    if not members:
        raise ValueError("No T5 daily neighbourhood visitor files found in the supplied source")

    segment_frames = []
    required_cols = ("date_dt", "cod_municipio", "cod_barrio", "origen", "tipo_visitante", "visitantes")
    for member in sorted(members, key=lambda x: x.name):
        sn = T.sniff(member)
        need = {key: sn.col(key) for key in required_cols}
        missing = [key for key, value in need.items() if value is None]
        if missing:
            raise ValueError(f"{member.name}: T5 is missing required columns {missing}")
        with member.open() as fh:
            reader = pd.read_csv(fh, sep=sn.sep, encoding=sn.encoding,
                                 usecols=list(need.values()), dtype=str,
                                 keep_default_na=False, chunksize=chunksize)
            for chunk in reader:
                day = _parse_day(chunk[need["date_dt"]], date_format)
                municipality = chunk[need["cod_municipio"]].astype(str).str.strip().str.lstrip("0")
                origin = chunk[need["origen"]].astype(str).str.strip().map(ORIGINS)
                visitor_type = chunk[need["tipo_visitante"]].astype(str).str.strip()
                code9 = chunk[need["cod_barrio"]].map(C.normalise_code)
                barrio = code9.map(cmap.mapping)
                visitors = pd.to_numeric(chunk[need["visitantes"]], errors="coerce")
                keep = (day.notna() & municipality.eq("8019") & barrio.notna() &
                        origin.isin(("international", "national", "regional")))
                if not keep.any():
                    continue
                segment_frames.append(pd.DataFrame({
                    "date": day[keep].dt.normalize().to_numpy(),
                    "barrio": barrio[keep].astype(str).to_numpy(),
                    "origin": origin[keep].to_numpy(),
                    "visitor_type": visitor_type[keep].to_numpy(),
                    "visitors": visitors[keep].to_numpy(dtype=float),
                }))

    if not segment_frames:
        raise ValueError("T5 files were found but none of their rows mapped to Barcelona neighbourhoods")
    segments = pd.concat(segment_frames, ignore_index=True)
    segment_key = ["date", "barrio", "origin", "visitor_type"]
    duplicates = segments.duplicated(segment_key, keep=False)
    if duplicates.any():
        sample = segments.loc[duplicates, segment_key].head(3).to_dict("records")
        raise ValueError(f"Duplicate T5 daily segments; refusing to sum unique-visitor rows: {sample}")

    outputs = []
    variant_origins = {
        "all_visitors": {"international", "national", "regional"},
        "no_regional": {"international", "national"},
        "international": {"international"},
    }
    for variant, keep_origins in variant_origins.items():
        subset = segments[segments["origin"].isin(keep_origins)]
        grouped = subset.groupby(["date", "barrio"], as_index=False, sort=False)
        values = grouped["visitors"].sum(min_count=1).rename(columns={"visitors": variant})
        valid = grouped["visitors"].count().rename(columns={"visitors": f"valid_segments_{variant}"})
        out = values.merge(valid, on=["date", "barrio"], how="outer")
        expected = EXPECTED_SEGMENTS[variant]
        out[f"completeness_{variant}"] = (out[f"valid_segments_{variant}"] / expected).clip(upper=1.0)
        outputs.append(out)

    wide = outputs[0]
    for other in outputs[1:]:
        wide = wide.merge(other, on=["date", "barrio"], how="outer")
    return wide.sort_values(["date", "barrio"]).reset_index(drop=True)


def _name_to_code(codemap_path) -> dict[str, str]:
    names = pd.read_csv(codemap_path, dtype=str).dropna(subset=["name", "official"])
    out = {}
    for name, code in zip(names["name"], names["official"]):
        out.setdefault(C.name_key(name), str(code).zfill(2))
    return out


def _split_neighbourhood_names(value: str) -> list[str]:
    """Split semicolon-separated names, preserving semicolons inside parentheses."""
    parts, current = [], []
    depth = 0
    for char in str(value):
        if char == ";" and depth == 0:
            token = "".join(current).strip()
            parts.append(token or "<empty>")
            current = []
            continue
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        current.append(char)
    token = "".join(current).strip()
    parts.append(token or "<empty>")
    return parts


def _format_csv_rows(values) -> str:
    """Compact sorted CSV row numbers into ranges; row 1 is the header."""
    numbers = sorted({int(value) for value in values})
    if not numbers:
        return ""
    ranges = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = number
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def load_event_days(events_path, codemap_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read event days and require every named neighbourhood to map officially.

    Returns (complete event calendar, mapped direct-exposure rows). If even
    one neighbourhood token is blank, generic, outside the official 73-barri
    map, or otherwise unrecognized, raises an error listing all affected
    events and names. It never silently drops unmatched locations.
    """
    events = pd.read_csv(events_path, dtype=str, keep_default_na=False)
    # Spreadsheet/CSV row numbering: row 1 is the header, first record is row 2.
    events["csv_row_number"] = np.arange(2, len(events) + 2)
    required = {"event_id", "event_name", "category", "event_day_date", "neighbourhood_name"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Event CSV is missing columns: {sorted(missing)}")
    events["date"] = pd.to_datetime(events["event_day_date"], errors="coerce").dt.normalize()
    if events["date"].isna().any():
        raise ValueError("Event CSV has invalid event_day_date values")
    events["category"] = events["category"].astype(str).str.strip()
    if events["category"].eq("").any():
        raise ValueError("Event CSV has blank event categories")

    names = _name_to_code(codemap_path)
    direct, unmatched = [], []
    for row in events.to_dict("records"):
        tokens = _split_neighbourhood_names(row.get("neighbourhood_name", ""))
        found = set()
        for token in tokens:
            if token == "<empty>":
                unmatched.append({"event_id": row["event_id"], "event_name": row["event_name"],
                                  "date": row["event_day_date"], "unmatched_name": token,
                                  "venue_municipality": row.get("venue_municipality", ""),
                                  "location_scope": row.get("location_scope", ""),
                                  "csv_row_number": row["csv_row_number"]})
                continue
            key = C.name_key(token)
            if key in names:
                found.add(names[key])
                continue
            # Keep a named barrio even where the source adds a parenthetical note.
            bare = pd.Series([token]).str.replace(r"\s*\([^)]*\)\s*", " ", regex=True).iloc[0]
            key = C.name_key(bare)
            if key in names:
                found.add(names[key])
            else:
                unmatched.append({"event_id": row["event_id"], "event_name": row["event_name"],
                                  "date": row["event_day_date"], "unmatched_name": token,
                                  "venue_municipality": row.get("venue_municipality", ""),
                                  "location_scope": row.get("location_scope", ""),
                                  "csv_row_number": row["csv_row_number"]})
        for code in sorted(found):
            direct.append({"event_id": row["event_id"], "category": row["category"],
                           "date": row["date"], "barrio": code,
                           "venue_id": row.get("venue_id", "")})
    if unmatched:
        failures = pd.DataFrame(unmatched).drop_duplicates()
        grouped = (failures.groupby(
            ["event_id", "event_name", "unmatched_name", "venue_municipality", "location_scope"],
            dropna=False, as_index=False)
            .agg(event_dates=("date", lambda x: ", ".join(sorted(set(map(str, x))))),
                 csv_rows=("csv_row_number", _format_csv_rows))
            .sort_values(["event_id", "unmatched_name"]))
        lines = [
            "Event-neighbourhood mapping failed: no predictions were calculated.",
            f"{len(grouped)} unmatched event/name combinations across {len(failures)} event-day rows.",
            "Every neighbourhood name must match a `name` in mobility_monthly_od_codemap.csv.",
            "CSV row numbers count the header as row 1.",
            "Any output files from earlier runs are left untouched and are not refreshed by this failed run.",
            "Unmatched events and names:",
        ]
        for row in grouped.itertuples(index=False):
            lines.append(
                f"- CSV rows={row.csv_rows} | {row.event_id} | {row.event_name} | name={row.unmatched_name} | "
                f"municipality={row.venue_municipality or '<empty>'} | "
                f"scope={row.location_scope or '<empty>'} | dates={row.event_dates}"
            )
        raise EventNeighbourhoodMappingError("\n".join(lines))
    direct_cols = ["event_id", "category", "date", "barrio", "venue_id"]
    return events, pd.DataFrame(direct, columns=direct_cols).drop_duplicates(
        ["event_id", "category", "date", "barrio"])


def _prepare_flows(flows: pd.DataFrame) -> pd.DataFrame:
    f = flows.copy()
    f["month"] = pd.to_datetime(f["month"], errors="coerce")
    f = f[f["segment"].isin(("Internacional", "Nacional", "Regional"))].copy()
    f["viajes"] = pd.to_numeric(f["viajes"], errors="coerce").fillna(0.0)
    f["origin"] = f["origin"].astype(str).map(C.normalise_code)
    f["dest"] = f["dest"].astype(str).map(C.normalise_code)
    return f.dropna(subset=["month", "origin", "dest"])


def _mobility_weights(prepared_flows: pd.DataFrame, as_of: pd.Timestamp) -> dict[tuple[str, str], float]:
    """Normalized symmetric non-resident OD connectivity, using prior months only."""
    f = prepared_flows[prepared_flows["month"] < as_of.replace(day=1)]
    pair = f.groupby(["origin", "dest"], as_index=False)["viajes"].mean()
    symmetric: dict[tuple[str, str], float] = {}
    for row in pair.itertuples(index=False):
        source, dest = str(row.origin), str(row.dest)
        if source == dest:
            continue
        symmetric[(source, dest)] = symmetric.get((source, dest), 0.0) + float(row.viajes)
        symmetric[(dest, source)] = symmetric.get((dest, source), 0.0) + float(row.viajes)
    totals: dict[str, float] = {}
    for (source, _), value in symmetric.items():
        totals[source] = totals.get(source, 0.0) + value
    return {(source, dest): value / totals[source]
            for (source, dest), value in symmetric.items() if totals.get(source, 0.0) > 0}


def _latest_median(ordinary: pd.DataFrame, keys: list[str], output_name: str) -> pd.DataFrame:
    """For each seasonal cell, use the latest year available before the cutoff."""
    cols = [*keys, output_name]
    if ordinary.empty:
        return pd.DataFrame(columns=cols)
    by_year = ordinary.groupby([*keys, "year"], as_index=False)["visitors"].median()
    latest = by_year.groupby(keys)["year"].transform("max")
    return (by_year.loc[by_year["year"].eq(latest), [*keys, "visitors"]]
            .rename(columns={"visitors": output_name}).reset_index(drop=True))


def _attach_baseline(target: pd.DataFrame, history: pd.DataFrame,
                     event_dates: set[pd.Timestamp]) -> pd.DataFrame:
    """Attach a latest-year seasonal baseline and progressively broader fallbacks."""
    t = target.copy()
    h = history.loc[~history["date"].isin(event_dates) & history["visitors"].notna()].copy()
    for frame in (t, h):
        frame["year"] = frame["date"].dt.year
        frame["month_num"] = frame["date"].dt.month
        frame["weekday"] = frame["date"].dt.dayofweek

    cells = [
        (_latest_median(h, ["barrio", "month_num", "weekday"], "baseline_cell"),
         ["barrio", "month_num", "weekday"], "barrio_month_weekday_latest_year"),
        (_latest_median(h, ["barrio", "month_num"], "baseline_area_month"),
         ["barrio", "month_num"], "barrio_month_latest_year"),
        (_latest_median(h, ["barrio"], "baseline_area"), ["barrio"], "barrio_latest_year"),
        (_latest_median(h, ["month_num", "weekday"], "baseline_city_cell"),
         ["month_num", "weekday"], "city_median_month_weekday_latest_year"),
    ]
    t["baseline"] = np.nan
    t["baseline_method"] = "unavailable_no_prior_ordinary_days"
    for lookup, keys, method in cells:
        name = next(column for column in lookup.columns if column.startswith("baseline_"))
        t = t.merge(lookup, on=keys, how="left")
        use = t["baseline"].isna() & t[name].notna()
        t.loc[use, "baseline"] = t.loc[use, name]
        t.loc[use, "baseline_method"] = method
        t = t.drop(columns=name)
    return t


def _join_unique(values: pd.Series) -> str:
    return " | ".join(sorted({str(value).strip() for value in values if str(value).strip()}))


def _event_labels(calendar: pd.DataFrame, event_days: pd.DataFrame) -> pd.DataFrame:
    calendar = calendar.copy()
    label_columns = {
        "event_ids": ("event_id", _join_unique),
        "event_names": ("event_name", _join_unique),
        "event_categories": ("category", _join_unique),
    }
    optional = {
        "event_neighbourhoods": "neighbourhood_name",
        "location_scopes": "location_scope",
        "venue_municipalities": "venue_municipality",
        "schedule_evidence": "day_status_evidence",
        "schedule_source_published_on": "event_source_published_on",
    }
    for col in optional.values():
        if col not in calendar:
            calendar[col] = ""
    aggregations = {out: (source, fn) for out, (source, fn) in label_columns.items()}
    aggregations.update({out: (source, _join_unique) for out, source in optional.items()})
    aggregations["event_count"] = ("event_id", "nunique")
    grouped = calendar.groupby("date", as_index=False).agg(**aggregations)

    mapped = event_days.groupby("date")["event_id"].agg(lambda x: set(x)) if not event_days.empty else pd.Series(dtype=object)
    calendar_ids = calendar.groupby("date")["event_id"].agg(lambda x: set(x))
    grouped["mapped_event_count"] = grouped["date"].map(
        lambda date: len(mapped.get(date, set())) if len(mapped) else 0)
    grouped["unmapped_event_ids"] = grouped["date"].map(
        lambda date: _join_unique(pd.Series(sorted(calendar_ids.get(date, set()) - mapped.get(date, set()))))
        if len(mapped) else _join_unique(pd.Series(sorted(calendar_ids.get(date, set())))))
    return grouped


def _event_site_counts(event_days: pd.DataFrame) -> dict:
    sites = {}
    if event_days.empty:
        return sites
    grouped = event_days.drop_duplicates(["date", "category", "event_id", "barrio"]).groupby(["date", "category"])
    for key, group in grouped:
        sites[key] = group.groupby("barrio")["event_id"].nunique().to_dict()
    return sites


def _exposure_matrix(frame: pd.DataFrame, categories: list[str], event_counts: dict,
                     sites: dict, weights: dict) -> pd.DataFrame:
    names = ([f"citywide__{cat}" for cat in categories] +
             [f"direct__{cat}" for cat in categories] +
             [f"spillover__{cat}" for cat in categories])
    matrix = np.zeros((len(frame), len(names)), dtype=float)
    for i, (date, barrio) in enumerate(frame[["date", "barrio"]].itertuples(index=False, name=None)):
        for j, category in enumerate(categories):
            matrix[i, j] = event_counts.get((date, category), 0)
            for site, count in sites.get((date, category), {}).items():
                if site == barrio:
                    matrix[i, len(categories) + j] += count
                else:
                    matrix[i, 2 * len(categories) + j] += count * weights.get((site, barrio), 0.0)
    return pd.DataFrame(matrix, columns=names, index=frame.index)


def _fit_model(history: pd.DataFrame, calendar: pd.DataFrame, event_days: pd.DataFrame,
               flows: pd.DataFrame, as_of: pd.Timestamp, variant: str, ridge: float,
               categories: list[str], mobility_weights: Optional[dict] = None) -> dict:
    event_dates = set(calendar.loc[calendar["date"] <= as_of, "date"].unique())
    history = history.loc[history["date"] <= as_of].copy()
    event_history = history.loc[history["date"].isin(event_dates)].copy()
    history_panel = _attach_baseline(event_history, history, event_dates)
    baseline_log = np.log1p(history_panel["baseline"].clip(lower=0))
    history_panel["residual_log"] = np.log1p(history_panel["visitors"].clip(lower=0)) - baseline_log

    weights = mobility_weights if mobility_weights is not None else _mobility_weights(flows, as_of)
    counts = calendar.loc[calendar["date"] <= as_of].groupby(["date", "category"])["event_id"].nunique().to_dict()
    sites = _event_site_counts(event_days.loc[event_days["date"] <= as_of])
    exposures = _exposure_matrix(history_panel, categories, counts, sites, weights)
    feature_names = list(exposures.columns)
    history_panel[feature_names] = exposures
    train = history_panel[
        history_panel["date"].isin(event_dates) & history_panel["residual_log"].notna() &
        history_panel["baseline"].gt(0)
    ]
    x = train[feature_names].to_numpy(dtype=float)
    y = train["residual_log"].to_numpy(dtype=float)
    if len(train):
        mean_x = x.mean(axis=0)
        centered = x - mean_x
        beta = np.linalg.solve(centered.T @ centered + ridge * np.eye(len(feature_names)),
                               centered.T @ (y - y.mean()))
        intercept = float(y.mean() - mean_x @ beta)
    else:
        beta = np.zeros(len(feature_names), dtype=float)
        intercept = 0.0

    training_dates = int(train["date"].nunique())
    fitted = intercept + x @ beta if len(train) else np.array([], dtype=float)
    errors = y - fitted if len(train) else np.array([], dtype=float)
    if training_dates >= 10 and len(errors):
        centre = np.median(errors)
        sigma = max(0.05, 1.4826 * float(np.median(np.abs(errors - centre))))
        interval_status = "nominal_80pct_from_in_sample_residuals_uncalibrated"
    else:
        sigma = np.nan
        interval_status = "unavailable_fewer_than_10_prior_event_dates"
    return {"intercept": intercept, "beta": beta, "feature_names": feature_names,
            "weights": weights, "training_dates": training_dates,
            "training_rows": len(train), "sigma": sigma,
            "interval_status": interval_status, "variant": variant}


def estimate_event_impacts(daily: pd.DataFrame, event_days: pd.DataFrame, flows: pd.DataFrame,
                           variant: str = "international", as_of=None, ridge: float = 5.0,
                           event_calendar: Optional[pd.DataFrame] = None,
                           progress: bool = False) -> dict:
    """Estimate daily direct and spillover visitor counts using rolling as-of fits.

    Historical event dates are true day-ahead backtests: the model for date d is
    fit with visitor outcomes dated strictly before d. Future dates use the
    last available data date (or an earlier explicit ``as_of``). Outcomes are
    carried only in the ``actual`` column for retrospective comparison.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if ridge <= 0:
        raise ValueError("ridge must be greater than zero")
    if variant not in daily:
        raise ValueError(f"daily table has no {variant!r} visitor column")
    if daily.empty or "date" not in daily:
        raise ValueError("daily visitor table is empty or missing date")
    configured_as_of = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp(daily["date"].max()).normalize()
    available_through = min(configured_as_of, pd.Timestamp(daily["date"].max()).normalize())

    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["barrio"] = d["barrio"].astype(str).str.zfill(2)
    d["visitors"] = pd.to_numeric(d[variant], errors="coerce")
    completeness_col = f"completeness_{variant}"
    d["actual_completeness"] = pd.to_numeric(d.get(completeness_col, np.nan), errors="coerce")

    e = event_days.copy()
    if not e.empty:
        e["date"] = pd.to_datetime(e["date"]).dt.normalize()
        e["barrio"] = e["barrio"].astype(str).str.zfill(2)
    calendar = event_calendar.copy() if event_calendar is not None else e.copy()
    if "date" not in calendar and "event_day_date" in calendar:
        calendar["date"] = calendar["event_day_date"]
    if "event_id" not in calendar or calendar.empty:
        raise ValueError("No event-day rows are available for prediction")
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.normalize()
    calendar["category"] = calendar["category"].astype(str).str.strip()
    categories = sorted(calendar["category"].dropna().unique())
    labels = _event_labels(calendar, e)
    prepared_flows = _prepare_flows(flows)
    target_counts = calendar.groupby(["date", "category"])["event_id"].nunique().to_dict()
    target_sites = _event_site_counts(e)
    all_areas = sorted({str(code).zfill(2) for code in C.OFFICIAL_CODES})
    target_dates = sorted(calendar["date"].unique())
    predictions, coefficient_rows, coverage_rows = [], [], []
    weight_cache = {}
    model_cache = {}
    history_cache = {}

    for i, event_date in enumerate(target_dates, start=1):
        if progress and (i == 1 or i % 30 == 0 or i == len(target_dates)):
            print(f"{variant}: fitting event date {i}/{len(target_dates)}", flush=True)
        event_date = pd.Timestamp(event_date).normalize()
        is_backtest = event_date <= available_through
        model_as_of = event_date - pd.Timedelta(days=1) if is_backtest else available_through
        model_key = model_as_of.strftime("%Y-%m-%d")
        if is_backtest:
            # Historical cutoffs are unique, so do not retain a growing copy
            # of the daily panel for every backtest date.
            history = d.loc[d["date"] <= model_as_of].copy()
        else:
            if model_key not in history_cache:
                history_cache[model_key] = d.loc[d["date"] <= model_as_of].copy()
            history = history_cache[model_key]
        # Cache the monthly network because the mobility input is monthly.
        cache_key = model_as_of.strftime("%Y-%m")
        if cache_key not in weight_cache:
            weight_cache[cache_key] = _mobility_weights(prepared_flows, model_as_of)
        if is_backtest:
            model = _fit_model(history, calendar, e, prepared_flows, model_as_of,
                               variant, ridge, categories, weight_cache[cache_key])
        else:
            if model_key not in model_cache:
                model_cache[model_key] = _fit_model(history, calendar, e, prepared_flows, model_as_of,
                                                    variant, ridge, categories, weight_cache[cache_key])
            model = model_cache[model_key]
        grid = pd.DataFrame({"date": [event_date] * len(all_areas), "barrio": all_areas})
        grid = _attach_baseline(grid, history, set(calendar.loc[calendar["date"] <= model_as_of, "date"].unique()))
        # Target event schedule is known from the CSV; only model fitting is
        # restricted to prior event dates.
        exposures = _exposure_matrix(grid, categories, target_counts, target_sites, model["weights"])
        for col in model["feature_names"]:
            if col not in exposures:
                exposures[col] = 0.0
        exposures = exposures[model["feature_names"]]
        grid[model["feature_names"]] = exposures

        ncat = len(categories)
        city_log = exposures.iloc[:, :ncat].to_numpy() @ model["beta"][:ncat]
        direct_log = exposures.iloc[:, ncat:2 * ncat].to_numpy() @ model["beta"][ncat:2 * ncat]
        spill_log = exposures.iloc[:, 2 * ncat:].to_numpy() @ model["beta"][2 * ncat:]
        base_log = np.log1p(grid["baseline"].clip(lower=0))
        total_log_uplift = model["intercept"] + city_log + direct_log + spill_log
        predicted = np.maximum(0.0, np.expm1(base_log + total_log_uplift))
        sigma = model["sigma"]
        pred_low = np.maximum(0.0, np.expm1(base_log + total_log_uplift - 1.2816 * sigma)) if np.isfinite(sigma) else np.nan
        pred_high = np.maximum(0.0, np.expm1(base_log + total_log_uplift + 1.2816 * sigma)) if np.isfinite(sigma) else np.nan

        grid["actual"] = np.nan
        grid["actual_completeness"] = np.nan
        if event_date <= configured_as_of:
            actuals = d.loc[d["date"].eq(event_date), ["barrio", "visitors", "actual_completeness"]]
            grid = grid.merge(actuals, on="barrio", how="left", suffixes=("", "_observed"))
            grid["actual"] = grid["visitors"]
            grid["actual_completeness"] = grid["actual_completeness_observed"]
            grid = grid.drop(columns=["visitors", "actual_completeness_observed"])
        grid["predicted"] = predicted
        grid["predicted_delta"] = grid["predicted"] - grid["baseline"]
        grid["predicted_delta_pct"] = np.where(
            grid["baseline"].gt(0), 100 * grid["predicted_delta"] / grid["baseline"], np.nan)
        grid["uplift_log_citywide"] = city_log
        grid["uplift_log_direct"] = direct_log
        grid["uplift_log_spillover"] = spill_log
        grid["uplift_log_intercept"] = model["intercept"]
        grid["prediction_low_80"] = pred_low
        grid["prediction_high_80"] = pred_high
        grid["interval_status"] = model["interval_status"]
        grid["prediction_status"] = "rolling_backtest_day_ahead" if is_backtest else "forecast_as_of"
        grid["model_as_of"] = model_as_of
        grid["variant"] = variant
        grid["direct_event_count"] = exposures.iloc[:, ncat:2 * ncat].sum(axis=1).to_numpy()
        grid["spillover_exposure"] = exposures.iloc[:, 2 * ncat:].sum(axis=1).to_numpy()
        predictions.append(grid)

        coef = pd.DataFrame({"feature": ["__intercept__", *model["feature_names"]],
                             "coefficient_log_scale": [model["intercept"], *model["beta"]]})
        coef.insert(0, "prediction_date", event_date)
        coef.insert(1, "model_as_of", model_as_of)
        coefficient_rows.append(coef)
        coverage_rows.append({
            "prediction_date": event_date, "model_as_of": model_as_of,
            "prediction_status": "rolling_backtest_day_ahead" if is_backtest else "forecast_as_of",
            "variant": variant, "daily_rows_available": int(len(history)),
            "prior_event_dates": model["training_dates"], "training_rows": int(model["training_rows"]),
            "mapped_event_neighbourhoods": int(len(e.loc[e["date"].eq(event_date), "barrio"].unique())),
            "baseline_missing_neighbourhoods": int(grid["baseline"].isna().sum()),
            "interval_status": model["interval_status"],
        })

    pred = pd.concat(predictions, ignore_index=True).merge(labels, on="date", how="left")
    feature_cols = [col for col in pred if col.startswith(("citywide__", "direct__", "spillover__"))]
    columns = ["date", "barrio", "event_ids", "event_names", "event_categories", "event_neighbourhoods",
               "location_scopes", "venue_municipalities", "mapped_event_count", "unmapped_event_ids",
               "schedule_evidence", "schedule_source_published_on", "variant", "actual", "actual_completeness",
               "baseline", "baseline_method", "predicted", "predicted_delta", "predicted_delta_pct",
               "uplift_log_intercept", "uplift_log_citywide", "uplift_log_direct", "uplift_log_spillover",
               "direct_event_count", "spillover_exposure", "prediction_low_80", "prediction_high_80",
               "interval_status", "prediction_status", *feature_cols, "model_as_of"]
    prediction = pred[columns].sort_values(["date", "barrio"]).reset_index(drop=True)
    return {
        "event_neighbourhood_predictions": prediction,
        "coefficients": pd.concat(coefficient_rows, ignore_index=True),
        "coverage": pd.DataFrame(coverage_rows),
    }


def run(tourism_zip, codemap_path, event_csv, mobility_csv, out_dir,
        variants=VARIANTS, as_of=None, ridge: float = 5.0,
        progress: bool = False) -> dict:
    # Validate the entire event-to-barri map before opening large visitor or
    # mobility datasets or performing any model calculations.
    event_calendar, event_days = load_event_days(event_csv, codemap_path)
    daily = load_daily_visitors(tourism_zip, codemap_path)
    flows = pd.read_csv(mobility_csv, dtype={"origin": str, "dest": str})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for variant in variants:
        result = estimate_event_impacts(daily, event_days, flows, variant=variant,
                                        as_of=as_of, ridge=ridge, event_calendar=event_calendar,
                                        progress=progress)
        result["event_neighbourhood_predictions"].to_csv(out / f"event_predictions_{variant}.csv", index=False)
        result["coefficients"].to_csv(out / f"event_coefficients_{variant}.csv", index=False)
        result["coverage"].to_csv(out / f"event_coverage_{variant}.csv", index=False)
        results[variant] = {
            "prediction_rows": len(result["event_neighbourhood_predictions"]),
            "latest_prior_event_dates": int(result["coverage"]["prior_event_dates"].max()),
        }
        del result
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description="Forecast daily event-associated visitor pressure by Barcelona barri")
    p.add_argument("--tourism", default="data/telefonica/output_limite_legal_turismo_v2.zip")
    p.add_argument("--codemap", default="data/telefonica/mobility_monthly_od_codemap.csv")
    p.add_argument("--events", default="data/public/events_bcn_2023_2025.csv")
    p.add_argument("--mobility", default="data/telefonica/mobility_monthly_od.csv")
    p.add_argument("--out", default="outputs/real/events")
    p.add_argument("--variant", choices=("all", *VARIANTS), default="all")
    p.add_argument("--as-of", help="Use visitor outcomes available through YYYY-MM-DD")
    p.add_argument("--ridge", type=float, default=5.0)
    args = p.parse_args(argv)
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    try:
        results = run(args.tourism, args.codemap, args.events, args.mobility, args.out,
                      variants=variants, as_of=args.as_of, ridge=args.ridge, progress=True)
    except EventNeighbourhoodMappingError as exc:
        p.exit(2, f"ERROR: {exc}\n")
    print("Event impact run complete; outputs are confidential and gitignored")
    for variant, summary in results.items():
        print(f"{variant}: {summary['prediction_rows']} predictions, "
              f"{summary['latest_prior_event_dates']} prior event dates available for the last model")


if __name__ == "__main__":
    main()
