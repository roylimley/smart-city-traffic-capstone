---
title: "Part 2 – Reproducible Traffic Analytics Pipeline: Methodology and Findings"
---

## Methodology

**Pipeline (`pipeline.py`).** Loading uses `try/except` for missing,
unreadable or empty files (no bare `except`). A schema check runs before any
processing. It confirms the nine expected columns are present and numeric
where required. The pipeline then runs seven cleaning steps, each with its own
log message:

1. Standardise categorical text (1,730 rows with inconsistent case).
2. Parse dates strictly.
3. Drop 17 exact duplicates.
4. Collapse 7,612 repeated hours to one row per hour. The most severe weather
   tag is kept, and the number of tags and any low-visibility tag are recorded.
5. Copy holiday names from the midnight row to the whole day (1,150 rows).
6. Impute the 10 zero-Kelvin temperatures and the 9,831 mm rainfall reading
   with the **median of the same calendar month**. A loop over months computes
   the right median for each month.
7. Flag 20 implausible near-zero daytime volumes.

The result is 48,204 rows in and 40,575 rows out: one row per hour, with no
impossible values.

**Feature engineering (`feature_engineering.py`)** adds 44 columns:

- **Time:** hour, day of week, month, year, weekend, holiday, workday,
  day type, rush hour and time-of-day band, plus **sin/cos cyclical
  encodings** of hour, day of week and month.
- **Weather:** temperature in °C, low-visibility, precipitation,
  heavy-weather and freezing indicators, a 0–4 severity score and 11 one-hot
  weather columns.
- **Scaling:** z-scores (temperature, cloud cover), min-max scaling
  (temperature, rain, cloud cover) and log-rain.
- **Target:** a **quartile-based `congestion_category`** with thresholds
  Q1 = 1,248.5, Q2 = 3,427 and Q3 = 4,952 (logged at DEBUG). This gives four
  balanced classes and adapts if the data changes. It sits alongside the
  Part 1 flag `is_congested` (volume > 5,500).

**Logging.** Each module calls `getLogger(__name__)`. Handlers (console and
`pipeline.log`) are set up only in the entry points. Every line records the
timestamp, level, module and message. The four levels are used consistently:
DEBUG for thresholds, medians and scaling values; INFO for milestones,
dataset shapes and saved files; WARNING for every dropped, modified or
imputed row; ERROR with `exc_info=True` and a clean exit code 1. Sample
normal, debug and error logs are included.

**CLI app (`cli_app/traffic_cli.py`)** has five commands: `query`, `peaks`,
`compare`, `recommend` and `day`. Each call is logged with its arguments.
Malformed input produces a one-line ERROR and exit code 2 instead of a
traceback. **Version control:** the work was saved in small commits, one per
task, and the README documents how to run everything.

## Findings (figures in `figures/`)

1. **Hourly demand by day type (Fig. 01).** Weekdays have two sharp commuter
   peaks: about 6,200 vehicles/hour at 07:00 and 6,300 at 16:00, both above
   the 5,500 congestion line. Weekends and holidays rise slowly to a single
   midday peak of about 4,400, so they never congest on average. Traffic
   management should focus on weekday peaks.
2. **Volume distribution (Fig. 02).** The distribution is bimodal: a cluster
   below 1,000 (night) and a broad daytime hump around 4,500–5,000.
   Quartiles are 1,249, 3,427 and 4,952. The mean (≈3,300) describes very few
   real hours, which is why the target uses quartiles rather than the mean.
3. **Weather on weekday daytime (Fig. 03).** Once time of day is held fixed,
   weather changes traffic only a little. Snow is the only common condition
   with a clear drop: 4,878 versus about 5,300 for clear or cloudy (−8%),
   with no overlap in the 95% confidence intervals. Fog and drizzle look
   higher but rest on 104–144 hours, so their confidence intervals are wide.
4. **Temperature vs traffic (Fig. 04).** The relationship is weak (r = 0.14).
   Traffic is lower below −20 °C and higher above 25 °C, but most of the
   spread is vertical at every temperature. Time of day dominates.
5. **Congestion heat map (Fig. 05).** Tuesday to Thursday at 16:00–17:00 are
   congested in about 95% of hours, and 07:00 in about 90%. Friday's
   afternoon peak starts earlier, around 14:00. Weekends almost never reach
   5,500.
6. **Monthly trend (Fig. 06).** Demand dips each December–January. There is
   an unusual low in July 2016 (about 2,800/hour), possibly roadworks, which
   should be checked before modelling. The Aug 2014 – Jun 2015 gap shows that
   year-on-year comparisons need coverage checks.

**Implications.** The cleaned, feature-rich table and the quartile target
feed directly into the Part 3 models. Part 2 shows that hour, day type and
holidays should be the main predictors, with weather as a secondary
adjustment.
