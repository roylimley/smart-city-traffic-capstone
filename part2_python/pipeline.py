"""Part 2, Task 1 – reproducible traffic data pipeline (entry point).

Stages: load raw CSV -> validate schema -> clean (one logged step each)
        -> save clean data -> feature engineering -> save features -> figures

Usage (from the repository root):
    python part2_python/pipeline.py                 # normal run (INFO and above)
    python part2_python/pipeline.py --debug         # also shows DEBUG values
    python part2_python/pipeline.py --input other.csv --skip-figures

Logging is configured ONLY here (console + part2_python/pipeline.log).
Every other module just calls logging.getLogger(__name__).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow "python part2_python/pipeline.py" from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_engineering  # noqa: E402
import visualizations        # noqa: E402

logger = logging.getLogger(__name__)

PART2_DIR = Path(__file__).resolve().parent
ROOT = PART2_DIR.parent
DEFAULT_INPUT = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
LOG_FILE = PART2_DIR / "pipeline.log"

EXPECTED_COLUMNS = {
    "holiday": "object", "temp": "float", "rain_1h": "float", "snow_1h": "float",
    "clouds_all": "int", "weather_main": "object", "weather_description": "object",
    "date_time": "object", "traffic_volume": "int",
}

# Plausible physical ranges used to flag impossible sensor values
TEMP_RANGE_K = (220.0, 320.0)       # about -53 °C to +47 °C
RAIN_MAX_MM_PER_H = 100.0           # far above any rainfall ever recorded in Minnesota
SNOW_MAX_MM_PER_H = 50.0
VOLUME_RANGE = (0, 10_000)          # a 3-4 lane freeway cannot carry > 10,000 veh/h

# Severity order used when the same hour has several weather records
WEATHER_SEVERITY = ["Clear", "Clouds", "Smoke", "Haze", "Mist", "Fog",
                    "Drizzle", "Rain", "Snow", "Squall", "Thunderstorm"]
LOW_VISIBILITY = {"Mist", "Fog", "Haze", "Smoke"}


class PipelineError(Exception):
    """Raised when the pipeline cannot continue."""


# ----------------------------------------------------------------------------
# Logging (entry point only)
# ----------------------------------------------------------------------------
def setup_logging(debug: bool = False, log_file: Path = LOG_FILE) -> None:
    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(file_handler)
    # third-party libraries are noisy at DEBUG level
    for noisy in ("matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ----------------------------------------------------------------------------
# Stage 1: load
# ----------------------------------------------------------------------------
def load_raw(path: Path) -> pd.DataFrame:
    """Load the raw CSV. 'None' in the holiday column is kept as text."""
    try:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise PipelineError(f"Input file not found: {path}") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise PipelineError(f"Could not parse {path.name}: {exc}") from exc
    logger.info("Loaded raw file %s: %d rows x %d columns", path.name, df.shape[0], df.shape[1])
    return df


# ----------------------------------------------------------------------------
# Stage 2: validate schema (before anything else touches the data)
# ----------------------------------------------------------------------------
def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise PipelineError(f"Schema check failed, missing columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Schema check: %d unexpected column(s) will be ignored: %s", len(extra), extra)
    for col, kind in EXPECTED_COLUMNS.items():
        if kind in ("float", "int") and not pd.api.types.is_numeric_dtype(df[col]):
            raise PipelineError(f"Schema check failed: column '{col}' should be numeric, "
                                f"found {df[col].dtype}")
    if df.empty:
        raise PipelineError("Schema check failed: file has no rows")
    logger.info("Schema validated: all %d expected columns present with numeric types where required",
                len(EXPECTED_COLUMNS))


# ----------------------------------------------------------------------------
# Stage 3: cleaning – each step logs its own message
# ----------------------------------------------------------------------------
def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    before_desc = df["weather_description"].copy()
    before_main = df["weather_main"].copy()
    df["weather_main"] = df["weather_main"].astype(str).str.strip().str.title()
    df["weather_main"] = df["weather_main"].replace({"Squalls": "Squall"})
    df["weather_description"] = df["weather_description"].astype(str).str.strip().str.lower()
    df["holiday"] = df["holiday"].fillna("None").astype(str).str.strip()
    changed = int(((before_desc != df["weather_description"]) | (before_main != df["weather_main"])).sum())
    if changed:
        logger.warning("Standardised categorical text in %d rows (inconsistent case, e.g. "
                       "'Sky is Clear' -> 'sky is clear', 'SQUALLS' -> 'squalls')", changed)
    unknown = sorted(set(df["weather_main"]) - set(WEATHER_SEVERITY))
    if unknown:
        logger.warning("Found %d unknown weather_main value(s): %s", len(unknown), unknown)
    logger.info("Categorical columns standardised: %d weather_main values, %d descriptions",
                df["weather_main"].nunique(), df["weather_description"].nunique())
    return df


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    parsed = pd.to_datetime(df["date_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    bad = int(parsed.isna().sum())
    if bad:
        logger.warning("Dropped %d rows with unparseable date_time values", bad)
    df["date_time"] = parsed
    df = df[parsed.notna()]
    future = df["date_time"] > pd.Timestamp.now()
    if future.any():
        logger.warning("Dropped %d rows with timestamps in the future", int(future.sum()))
        df = df[~future]
    logger.info("Parsed date_time: range %s to %s", df["date_time"].min(), df["date_time"].max())
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    dup = df.duplicated()
    if dup.any():
        logger.warning("Removed %d exact duplicate rows (identical in every column)", int(dup.sum()))
    return df[~dup]


def resolve_duplicate_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Same hour recorded several times with different weather tags.

    Keep ONE row per hour (traffic volume is identical across the copies) and
    choose the most severe weather tag. Record how many tags the hour had and
    whether any of them indicated low visibility, so nothing is lost.
    """
    df = df.copy()
    sev = {w: i for i, w in enumerate(WEATHER_SEVERITY)}
    df["_sev"] = df["weather_main"].map(sev).fillna(-1)
    grp = df.groupby("date_time")
    df["n_weather_records"] = grp["weather_main"].transform("size")
    df["any_low_visibility"] = grp["weather_main"].transform(lambda s: int(s.isin(LOW_VISIBILITY).any()))
    vol_conflict = int((grp["traffic_volume"].transform("nunique") > 1).sum())
    if vol_conflict:
        logger.warning("%d rows share a timestamp but have different traffic volumes; "
                       "the most severe weather row is kept", vol_conflict)
    before = len(df)
    df = (df.sort_values(["date_time", "_sev"], ascending=[True, False])
            .drop_duplicates(subset="date_time", keep="first")
            .drop(columns="_sev")
            .sort_values("date_time"))
    removed = before - len(df)
    if removed:
        logger.warning("Removed %d rows that repeated an existing hour with a different weather tag "
                       "(kept the most severe weather per hour)", removed)
    return df.reset_index(drop=True)


def propagate_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """In the raw data the holiday name only appears on the midnight row."""
    df = df.copy()
    day = df["date_time"].dt.normalize()
    names = df.loc[df["holiday"] != "None"].groupby(day)["holiday"].first()
    new = day.map(names)
    to_fill = (df["holiday"] == "None") & new.notna()
    df.loc[to_fill, "holiday"] = new[to_fill]
    if to_fill.any():
        logger.warning("Modified %d rows: holiday name copied from the midnight row to every hour "
                       "of the same date (%d holiday dates)", int(to_fill.sum()), len(names))
    return df


def impute_by_month(df: pd.DataFrame, column: str, bad_mask: pd.Series, reason: str) -> pd.DataFrame:
    """Replace flagged values with the median of valid values for the same calendar month.

    A loop over months is used on purpose: each month gets its own median
    (a January median for January errors, etc.) instead of one global value.
    """
    df = df.copy()
    n_bad = int(bad_mask.sum())
    if n_bad == 0:
        logger.info("No %s values outside the plausible range", column)
        return df
    month = df["date_time"].dt.month
    for m in sorted(month[bad_mask].unique()):
        valid = df.loc[(month == m) & ~bad_mask, column]
        median = float(valid.median()) if len(valid) else float(df.loc[~bad_mask, column].median())
        rows = bad_mask & (month == m)
        df.loc[rows, column] = median
        logger.debug("Month %02d: %s median used for imputation = %.3f (%d rows)",
                     m, column, median, int(rows.sum()))
    logger.warning("Imputed %d %s value(s) with the monthly median: %s", n_bad, column, reason)
    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Temperature: 0 K (absolute zero) and anything outside a plausible Minnesota range
    lo, hi = TEMP_RANGE_K
    df = impute_by_month(df, "temp", ~df["temp"].between(lo, hi),
                         f"outside plausible range {lo}-{hi} K (e.g. 0 K sensor errors)")
    # Rain: 9,831 mm in one hour is physically impossible
    df = impute_by_month(df, "rain_1h", df["rain_1h"] > RAIN_MAX_MM_PER_H,
                         f"rainfall above {RAIN_MAX_MM_PER_H:.0f} mm/h is physically implausible")
    df = impute_by_month(df, "snow_1h", df["snow_1h"] > SNOW_MAX_MM_PER_H,
                         f"snowfall above {SNOW_MAX_MM_PER_H:.0f} mm/h is implausible")
    # Clouds must be a percentage
    bad_clouds = ~df["clouds_all"].between(0, 100)
    if bad_clouds.any():
        df.loc[bad_clouds, "clouds_all"] = df["clouds_all"].clip(0, 100)
        logger.warning("Capped %d clouds_all values to the 0-100%% range", int(bad_clouds.sum()))
    else:
        logger.info("clouds_all values all within 0-100%")
    # Traffic volume: drop impossible values, flag suspicious near-zero hours
    lo_v, hi_v = VOLUME_RANGE
    bad_vol = ~df["traffic_volume"].between(lo_v, hi_v)
    if bad_vol.any():
        logger.warning("Dropped %d rows with impossible traffic_volume outside %d-%d",
                       int(bad_vol.sum()), lo_v, hi_v)
        df = df[~bad_vol]
    else:
        logger.info("traffic_volume values all within %d-%d", lo_v, hi_v)
    # Daytime hours (06-21) with almost no traffic are likely sensor outages or closures
    hour = df["date_time"].dt.hour
    suspicious = (df["traffic_volume"] < 100) & hour.between(6, 21)
    df["suspect_volume"] = suspicious.astype(int)
    if suspicious.any():
        logger.warning("Flagged %d daytime rows with traffic_volume < 100 as suspect_volume=1 "
                       "(kept; probable sensor outage or road closure)", int(suspicious.sum()))
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    rows_in = len(df)
    df = standardise_categoricals(df)
    df = parse_datetimes(df)
    df = remove_exact_duplicates(df)
    df = resolve_duplicate_hours(df)
    df = propagate_holidays(df)
    df = handle_outliers(df)
    gaps = df["date_time"].diff().dt.total_seconds().div(3600).gt(24 * 7).sum()
    logger.info("Cleaning finished: %d rows in, %d rows out; %d gaps longer than 7 days in the timeline",
                rows_in, len(df), int(gaps))
    return df.reset_index(drop=True)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(path, index=False)
    except OSError as exc:
        raise PipelineError(f"Could not write {path}: {exc}") from exc
    logger.info("Saved %s (%d rows x %d columns)", path.relative_to(ROOT), df.shape[0], df.shape[1])


def run(input_path: Path, skip_figures: bool = False) -> int:
    raw = load_raw(input_path)
    validate_schema(raw)
    cleaned = clean(raw)
    save_csv(cleaned, PROCESSED_DIR / "traffic_clean.csv")
    features = feature_engineering.build_features(cleaned)
    save_csv(features, PROCESSED_DIR / "traffic_features.csv")
    if not skip_figures:
        visualizations.make_all(features, PART2_DIR / "figures")
    logger.info("Pipeline completed successfully")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Traffic data pipeline")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="raw CSV file")
    parser.add_argument("--debug", action="store_true", help="show DEBUG messages")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--log-file", type=Path, default=LOG_FILE)
    args = parser.parse_args(argv)
    setup_logging(args.debug, args.log_file)
    try:
        return run(args.input, args.skip_figures)
    except PipelineError as exc:
        logger.error("Pipeline stopped: %s", exc, exc_info=True)
        return 1
    except (ValueError, KeyError, OSError) as exc:
        logger.error("Pipeline stopped by an unexpected data error: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
