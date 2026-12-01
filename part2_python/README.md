# Part 2 – Reproducible Traffic Analytics Pipeline (Python)

## Structure

```
part2_python/
├── pipeline.py              # ENTRY POINT: load → validate → clean → features → figures
├── feature_engineering.py   # Task 2: ML-ready features (module, no logging config)
├── visualizations.py        # Task 3: Matplotlib figures (module, no logging config)
├── cli_app/
│   ├── traffic_cli.py       # Task 4: command-line app (5 commands)
│   └── cli_app.log          # sample CLI log
├── figures/                 # 6 PNG figures written by the pipeline
├── pipeline.log             # sample log from a normal run
├── logs/
│   ├── pipeline_debug_sample.log   # same run with --debug (shows DEBUG values)
│   └── pipeline_error_sample.log   # run with a missing input file (ERROR + exit 1)
├── report.md / report.pdf   # 1–2 page methodology and findings report
└── README.md
```

Outputs go to `data/processed/traffic_clean.csv` (40,575 × 12) and
`data/processed/traffic_features.csv` (40,575 × 56).

## How to run

```bash
# from the repository root
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python part2_python/pipeline.py                  # normal run
python part2_python/pipeline.py --debug          # include DEBUG values (thresholds, medians, scaling)
python part2_python/pipeline.py --skip-figures   # data only
```

## Mini application

```bash
python part2_python/cli_app/traffic_cli.py query     --datetime "2017-06-01 08:00"
python part2_python/cli_app/traffic_cli.py peaks     --top 5 --day-type Weekday
python part2_python/cli_app/traffic_cli.py compare   --year 2017
python part2_python/cli_app/traffic_cli.py recommend --day-type Weekday --start 6 --end 20 --weather Snow
python part2_python/cli_app/traffic_cli.py day       --date 2017-12-25
python part2_python/cli_app/traffic_cli.py --help
```

Invalid input (e.g. `--datetime "2017-13-45"`) prints a one-line `ERROR:`
message and exits with code 2. It never shows a raw traceback.

## Logging configuration

| Item | Setting |
|---|---|
| Logger per module | `logger = logging.getLogger(__name__)` in every file. The root logger is never used directly in library code |
| Where handlers are configured | **Only in the entry points**: `setup_logging()` in `pipeline.py` and in `cli_app/traffic_cli.py` |
| Pipeline outputs | Console (stdout) **and** `part2_python/pipeline.log` (overwritten each run; change with `--log-file`) |
| CLI outputs | `part2_python/cli_app/cli_app.log` (appended: an audit trail of every command). Only WARNING/ERROR go to the screen, so answers stay readable |
| Format | `timestamp \| LEVEL \| module name \| message` |
| Default level | INFO. Use `--debug` to switch to DEBUG |

**What each level means in this project**

| Level | Used for | Examples |
|---|---|---|
| DEBUG | Intermediate values not in the output (only with `--debug`) | quartile thresholds, monthly medians used for imputation, scaling mean/std |
| INFO | Normal milestones | file loaded with rows × columns, schema valid, shape before/after feature engineering, each figure saved with its path, CLI command + arguments |
| WARNING | Data changed or something unexpected but recoverable | rows dropped (duplicates), values imputed (0 K temperatures, 9,831 mm rain), holiday labels copied, suspect volumes flagged, no record for a queried hour |
| ERROR | The run or command cannot continue | missing/unreadable input file, schema failure (logged with `exc_info=True`, exit code 1); invalid CLI input (exit code 2) |

`print()` appears only in the CLI, for the answer shown to the user.

## Cleaning steps (each logged separately)

1. Standardise categorical text. 1,730 rows had inconsistent case, e.g.
   "Sky is Clear" / "sky is clear" and "SQUALLS".
2. Parse and validate `date_time` (strict format; reject future dates).
3. Remove 17 exact duplicate rows.
4. Resolve 7,612 repeated hours, where the same hour was logged with several
   weather tags. Keep one row per hour with the **most severe** weather, and
   record `n_weather_records` and `any_low_visibility`.
5. Copy the holiday name from the midnight row to all 24 hours of that date
   (1,150 rows).
6. Impute impossible values with the **median for the same calendar month**,
   using a loop over months: 10 × 0 K temperatures and 1 × 9,831 mm rain.
   Check snow, clouds (0–100%) and volume (0–10,000).
7. Flag 20 daytime hours with fewer than 100 vehicles as `suspect_volume`
   (kept, but flagged).

## Congestion target (documented logic)

`congestion_category` uses the **quartiles of traffic_volume** in the cleaned
data: Low ≤ Q1 (1,248.5) < Medium ≤ Q2 (3,427) < High ≤ Q3 (4,952) < Severe.
This gives four balanced classes of about 10,140 hours each.
`is_congested` keeps the Part 1 definition (volume > 5,500).
