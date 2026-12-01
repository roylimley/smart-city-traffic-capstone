"""Part 2, Task 4 – Mini Traffic Analytics command-line application.

Queries the processed dataset produced by pipeline.py
(data/processed/traffic_features.csv).

Commands
--------
  query      Traffic and weather at a specific date/time
             python part2_python/cli_app/traffic_cli.py query --datetime "2017-06-01 08:00"
  peaks      Busiest hours of the week (high-traffic periods)
             python part2_python/cli_app/traffic_cli.py peaks --top 5 [--day-type Weekday]
  compare    Weekday vs weekend vs holiday traffic
             python part2_python/cli_app/traffic_cli.py compare [--year 2017]
  recommend  Recommended travel windows (lowest typical traffic)
             python part2_python/cli_app/traffic_cli.py recommend --day-type Weekday --start 6 --end 20 [--weather Rain]
  day        Hour-by-hour traffic and weather for one date
             python part2_python/cli_app/traffic_cli.py day --date 2017-12-25

Logging: every command and its arguments are logged at INFO to
part2_python/cli_app/cli_app.log. Invalid input (e.g. a malformed date) is
logged as a clear ERROR and shown as a one-line message, never a traceback.
print() is used only for the answers shown to the user.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]
DATA = ROOT / "data" / "processed" / "traffic_features.csv"
LOG_FILE = APP_DIR / "cli_app.log"
DAY_TYPES = ("Weekday", "Weekend", "Holiday")


class UserInputError(ValueError):
    """Bad input from the user: logged as ERROR and shown without a traceback."""


def setup_logging(debug: bool = False) -> None:
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")   # append: full audit trail
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler(sys.stderr)                      # only problems on screen
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root.addHandler(file_handler)
    root.addHandler(console)


def load_data(path: Path = DATA) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise UserInputError(f"Processed data not found at {path}. Run part2_python/pipeline.py first.") from exc
    logger.info("Loaded processed data: %d rows x %d columns", *df.shape)
    return df


def parse_datetime(text: str) -> datetime:
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    raise UserInputError(f"Invalid date/time '{text}'. Use the format YYYY-MM-DD HH:MM, e.g. 2017-06-01 08:00")


def parse_date(text: str) -> datetime:
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%d")
    except ValueError as exc:
        raise UserInputError(f"Invalid date '{text}'. Use the format YYYY-MM-DD, e.g. 2017-12-25") from exc


def check_hour(h: int, name: str) -> int:
    if not 0 <= h <= 23:
        raise UserInputError(f"--{name} must be an hour between 0 and 23 (got {h})")
    return h


def level(volume: float) -> str:
    if volume > 5500:
        return "HIGH (congested)"
    if volume >= 4500:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_query(df: pd.DataFrame, args) -> str:
    when = parse_datetime(args.datetime).replace(minute=0, second=0)
    row = df[df["date_time"] == pd.Timestamp(when)]
    if row.empty:
        nearest = df.iloc[(df["date_time"] - pd.Timestamp(when)).abs().argsort()[:1]]
        logger.warning("No record for %s; nearest record is %s", when, nearest["date_time"].iloc[0])
        same = df[(df["hour"] == when.hour) & (df["day_of_week"] == when.weekday())]
        return (f"No sensor record for {when:%Y-%m-%d %H:00}. Nearest record: "
                f"{nearest['date_time'].iloc[0]:%Y-%m-%d %H:00}.\n"
                f"Typical traffic for a {when:%A} at {when:%H}:00: "
                f"{same['traffic_volume'].mean():,.0f} vehicles/hour ({level(same['traffic_volume'].mean())}).")
    r = row.iloc[0]
    typical = df[(df["hour"] == r["hour"]) & (df["day_type"] == r["day_type"])]["traffic_volume"].mean()
    diff = (r["traffic_volume"] - typical) / typical * 100
    return (f"{when:%A %d %B %Y, %H:00} ({r['day_type']}{', ' + r['holiday'] if r['holiday'] != 'None' else ''})\n"
            f"  Traffic volume : {r['traffic_volume']:,} vehicles/hour -> {level(r['traffic_volume'])}\n"
            f"  Typical for this hour and day type: {typical:,.0f} ({diff:+.0f}%)\n"
            f"  Weather        : {r['weather_main']} ({r['weather_description']}), "
            f"{r['temp_c']:.1f} °C, clouds {r['clouds_all']}%, rain {r['rain_1h']} mm/h, snow {r['snow_1h']} mm/h")


def cmd_peaks(df: pd.DataFrame, args) -> str:
    if args.top < 1 or args.top > 50:
        raise UserInputError("--top must be between 1 and 50")
    d = df if args.day_type is None else df[df["day_type"] == args.day_type]
    g = (d.groupby(["day_name", "day_of_week", "hour"])
           .agg(avg=("traffic_volume", "mean"), congested=("is_congested", "mean"), n=("traffic_volume", "size"))
           .reset_index().sort_values("avg", ascending=False).head(args.top))
    lines = [f"Top {args.top} busiest hours of the week" + (f" ({args.day_type})" if args.day_type else "") + ":"]
    for i, r in enumerate(g.itertuples(), 1):
        lines.append(f"  {i:>2}. {r.day_name:<9} {r.hour:02d}:00  avg {r.avg:,.0f} veh/h, "
                     f"congested {r.congested:.0%} of the time (n={r.n})")
    return "\n".join(lines)


def cmd_compare(df: pd.DataFrame, args) -> str:
    d = df if args.year is None else df[df["year"] == args.year]
    if d.empty:
        raise UserInputError(f"No data for year {args.year}. Available years: "
                             f"{sorted(df['year'].unique().tolist())}")
    g = d.groupby("day_type").agg(avg=("traffic_volume", "mean"), peak=("traffic_volume", "max"),
                                  congested=("is_congested", "mean"), hours=("traffic_volume", "size"))
    g = g.reindex([t for t in DAY_TYPES if t in g.index])
    busiest = d.groupby(["day_type", "hour"])["traffic_volume"].mean()
    lines = [f"Traffic by day type{' in ' + str(args.year) if args.year else ''}:",
             f"  {'Day type':<9} {'Avg veh/h':>10} {'Max':>7} {'% congested':>12} {'Busiest hour':>13} {'Hours':>7}"]
    for t, r in g.iterrows():
        bh = int(busiest[t].idxmax())
        lines.append(f"  {t:<9} {r['avg']:>10,.0f} {r['peak']:>7,.0f} {r['congested']:>12.1%} {bh:>10}:00 {int(r['hours']):>7,}")
    if {"Weekday", "Weekend"} <= set(g.index):
        diff = (g.loc["Weekday", "avg"] / g.loc["Weekend", "avg"] - 1) * 100
        lines.append(f"Weekdays carry {diff:.0f}% more traffic per hour than weekends.")
    return "\n".join(lines)


def cmd_recommend(df: pd.DataFrame, args) -> str:
    start, end = check_hour(args.start, "start"), check_hour(args.end, "end")
    if start > end:
        raise UserInputError("--start must be earlier than or equal to --end")
    d = df[(df["day_type"] == args.day_type) & df["hour"].between(start, end)]
    note = ""
    if args.weather:
        w = d[d["weather_main"].str.lower() == args.weather.lower()]
        if len(w) < 50:
            logger.warning("Only %d hours with weather=%s; using all weather instead", len(w), args.weather)
            note = f"(Too little {args.weather} data; using all weather conditions.)\n"
        else:
            d = w
    prof = d.groupby("hour")["traffic_volume"].agg(["mean", "count"])
    best = prof["mean"].nsmallest(3)
    worst = prof["mean"].idxmax()
    lines = [note + f"Recommended travel windows, {args.day_type.lower()}s between {start:02d}:00 and {end:02d}:00"
             + (f" in {args.weather}" if args.weather and not note else "") + ":"]
    for h, v in best.items():
        lines.append(f"  {h:02d}:00-{h + 1:02d}:00  typical {v:,.0f} veh/h ({level(v)})")
    lines.append(f"Avoid {worst:02d}:00-{worst + 1:02d}:00 (typical {prof['mean'].max():,.0f} veh/h).")
    return "\n".join(lines)


def cmd_day(df: pd.DataFrame, args) -> str:
    day = parse_date(args.date)
    d = df[df["date_time"].dt.normalize() == pd.Timestamp(day)]
    if d.empty:
        raise UserInputError(f"No records for {day:%Y-%m-%d}. Data covers "
                             f"{df['date_time'].min():%Y-%m-%d} to {df['date_time'].max():%Y-%m-%d}, with gaps.")
    lines = [f"{day:%A %d %B %Y} – {d['day_type'].iloc[0]}"
             + (f" ({d['holiday'].iloc[0]})" if d['holiday'].iloc[0] != 'None' else ""),
             f"  Total {d['traffic_volume'].sum():,} vehicles over {len(d)} recorded hours; "
             f"peak {d['traffic_volume'].max():,} at {int(d.loc[d['traffic_volume'].idxmax(), 'hour']):02d}:00",
             "  Hour  Volume  Level              Weather         Temp"]
    for r in d.itertuples():
        lines.append(f"  {r.hour:02d}:00 {r.traffic_volume:>6,}  {level(r.traffic_volume):<18} "
                     f"{r.weather_main:<14} {r.temp_c:5.1f} °C")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="traffic_cli", description="I-94 traffic analytics")
    p.add_argument("--debug", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("query", help="traffic and weather at a date/time")
    q.add_argument("--datetime", required=True, help='e.g. "2017-06-01 08:00"')
    k = sub.add_parser("peaks", help="busiest hours of the week")
    k.add_argument("--top", type=int, default=5)
    k.add_argument("--day-type", choices=DAY_TYPES)
    c = sub.add_parser("compare", help="weekday vs weekend vs holiday")
    c.add_argument("--year", type=int)
    r = sub.add_parser("recommend", help="best travel windows")
    r.add_argument("--day-type", choices=DAY_TYPES, default="Weekday")
    r.add_argument("--start", type=int, default=6)
    r.add_argument("--end", type=int, default=20)
    r.add_argument("--weather", help="e.g. Clear, Rain, Snow")
    d = sub.add_parser("day", help="hour-by-hour view of one date")
    d.add_argument("--date", required=True, help="YYYY-MM-DD")
    return p


COMMANDS = {"query": cmd_query, "peaks": cmd_peaks, "compare": cmd_compare,
            "recommend": cmd_recommend, "day": cmd_day}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    arg_view = {k: v for k, v in vars(args).items() if k not in ("command", "debug")}
    logger.info("Command invoked: %s with arguments %s", args.command, arg_view)
    try:
        df = load_data()
        answer = COMMANDS[args.command](df, args)
    except UserInputError as exc:
        logger.error("Invalid input for command '%s': %s", args.command, exc)
        return 2
    except (OSError, pd.errors.ParserError, KeyError) as exc:
        logger.error("Command '%s' failed: %s", args.command, exc, exc_info=True)
        return 1
    print(answer)
    logger.info("Command %s completed", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
