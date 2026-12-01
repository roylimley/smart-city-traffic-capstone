"""Part 1, Tasks 2 and 3: descriptive statistics, correlation and probability.

Usage (from the repository root):
    python part1_data_analytics/statistics/stats_probability.py

Writes part1_data_analytics/statistics/results.json and results.md.

Main figures use the dataset exactly as delivered (48,204 rows), which is what
the brief asks for. A sensitivity check repeats the key numbers after removing
the 10 impossible 0 K temperature readings and duplicate hours.
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
OUT_DIR = Path(__file__).resolve().parent

CONGESTION_THRESHOLD = 5500   # vehicles per hour (brief)
HIGH_TEMP_K = 292             # brief: high temperature > 292 K


def describe_volume(v: pd.Series) -> dict:
    return {
        "n": int(v.size),
        "mean": round(float(v.mean()), 2),
        "median": float(v.median()),
        "std_sample": round(float(v.std(ddof=1)), 2),
        "variance_sample": round(float(v.var(ddof=1)), 2),
        "min": int(v.min()),
        "max": int(v.max()),
        "range": int(v.max() - v.min()),
        "q1": float(v.quantile(0.25)),
        "q3": float(v.quantile(0.75)),
        "iqr": float(v.quantile(0.75) - v.quantile(0.25)),
        "coefficient_of_variation_pct": round(float(v.std(ddof=1) / v.mean() * 100), 1),
        "skewness": round(float(stats.skew(v)), 3),
    }


def correlation(df: pd.DataFrame) -> dict:
    r, p = stats.pearsonr(df["temp"], df["traffic_volume"])
    rho, p_s = stats.spearmanr(df["temp"], df["traffic_volume"])
    return {"pearson_r": round(float(r), 4), "pearson_p_value": float(p),
            "r_squared": round(float(r) ** 2, 4),
            "spearman_rho": round(float(rho), 4), "spearman_p_value": float(p_s)}


def probabilities(df: pd.DataFrame) -> dict:
    cong = df["traffic_volume"] > CONGESTION_THRESHOLD
    clear = df["weather_main"] == "Clear"
    clouds = df["weather_main"] == "Clouds"
    hot = df["temp"] > HIGH_TEMP_K
    n = len(df)

    p_c = cong.mean()
    p_clear = clear.mean()
    p_c_and_clear = (cong & clear).mean()
    p_clear_given_c = (cong & clear).sum() / cong.sum()
    p_hot_given_c = (cong & hot).sum() / cong.sum()
    p_hot = hot.mean()
    p_c_given_clear = (cong & clear).sum() / clear.sum()
    p_c_given_clouds = (cong & clouds).sum() / clouds.sum()

    # Odds ratio of congestion, clear vs cloudy (2x2 table)
    a = int((cong & clear).sum());  b = int((~cong & clear).sum())
    c = int((cong & clouds).sum()); d = int((~cong & clouds).sum())
    odds_ratio = (a / b) / (c / d)
    se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    ci = np.exp(np.log(odds_ratio) + np.array([-1.96, 1.96]) * se_log_or)
    chi2, chi_p, _, _ = stats.chi2_contingency(pd.crosstab(cong, clear))

    return {
        "n_rows": n,
        "congested_hours": int(cong.sum()),
        "P(Congestion)": round(float(p_c), 4),
        "P(Clear)": round(float(p_clear), 4),
        "P(Congestion AND Clear)": round(float(p_c_and_clear), 4),
        "P(Congestion) x P(Clear)": round(float(p_c * p_clear), 4),
        "independence_difference": round(float(p_c_and_clear - p_c * p_clear), 4),
        "P(Clear | Congestion)": round(float(p_clear_given_c), 4),
        "P(High temp)": round(float(p_hot), 4),
        "P(High temp | Congestion)": round(float(p_hot_given_c), 4),
        "P(Congestion | Clear)": round(float(p_c_given_clear), 4),
        "P(Congestion | Clouds)": round(float(p_c_given_clouds), 4),
        "odds_table": {"clear_congested": a, "clear_not": b, "clouds_congested": c, "clouds_not": d},
        "odds_clear": round(a / b, 4),
        "odds_clouds": round(c / d, 4),
        "odds_ratio_clear_vs_clouds": round(float(odds_ratio), 4),
        "odds_ratio_95ci": [round(float(x), 4) for x in ci],
        "chi2_congestion_vs_clear": round(float(chi2), 2),
        "chi2_p_value": float(chi_p),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    try:
        df = pd.read_csv(RAW_CSV, keep_default_na=False)
    except (OSError, pd.errors.ParserError) as exc:
        logger.error("Could not read %s: %s", RAW_CSV, exc, exc_info=True)
        return 1
    logger.info("Loaded %d rows x %d columns", *df.shape)

    clean = df[df["temp"] > 0].drop_duplicates(subset="date_time", keep="first")
    logger.warning("Sensitivity set drops %d rows (0 K temperatures and duplicate hours)",
                   len(df) - len(clean))

    results = {
        "descriptive_statistics_raw": describe_volume(df["traffic_volume"]),
        "correlation_temp_volume_raw": correlation(df),
        "correlation_temp_volume_without_0K": correlation(df[df["temp"] > 0]),
        "probability_raw": probabilities(df),
        "sensitivity_clean_unique_hours": {
            "descriptive_statistics": describe_volume(clean["traffic_volume"]),
            "correlation": correlation(clean),
            "probability": probabilities(clean),
        },
    }
    # Confounding check: clear skies are more common at night, when traffic is low.
    hour = pd.to_datetime(df["date_time"]).dt.hour
    day = df[(hour >= 7) & (hour <= 18)]
    results["probability_daytime_7_to_18"] = probabilities(day)
    clear_night_share = float((df.loc[df["weather_main"] == "Clear"].pipe(
        lambda x: ~pd.to_datetime(x["date_time"]).dt.hour.between(7, 18))).mean())
    results["share_of_clear_hours_at_night"] = round(clear_night_share, 4)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))

    d, c, c0, p = (results["descriptive_statistics_raw"], results["correlation_temp_volume_raw"],
                   results["correlation_temp_volume_without_0K"], results["probability_raw"])
    md = f"""# Part 1 – Statistics and probability results

Source: `data/raw/Metro_Interstate_Traffic_Volume.csv` as delivered ({d['n']:,} rows).
Re-generate with `python part1_data_analytics/statistics/stats_probability.py`.

## Task 2.1 Traffic volume statistics

| Statistic | Value |
|---|---|
| Mean | {d['mean']:,.2f} vehicles/hour |
| Median | {d['median']:,.0f} |
| Standard deviation (sample) | {d['std_sample']:,.2f} |
| Variance (sample) | {d['variance_sample']:,.2f} |
| Range | {d['range']:,} (min {d['min']}, max {d['max']:,}) |
| Interquartile range | {d['iqr']:,.0f} (Q1 {d['q1']:,.0f}, Q3 {d['q3']:,.0f}) |
| Coefficient of variation | {d['coefficient_of_variation_pct']}% |
| Skewness | {d['skewness']} |

## Task 2.2 Correlation: temperature vs traffic volume

| Measure | All rows | Without the 10 impossible 0 K rows |
|---|---|---|
| Pearson r | {c['pearson_r']} | {c0['pearson_r']} |
| r² (share of variance explained) | {c['r_squared']} | {c0['r_squared']} |
| Spearman rho | {c['spearman_rho']} | {c0['spearman_rho']} |
| p-value (Pearson) | {c['pearson_p_value']:.2e} | {c0['pearson_p_value']:.2e} |

## Task 3 Probability (congestion = volume > {CONGESTION_THRESHOLD:,})

| Quantity | Value |
|---|---|
| P(Congestion) | {p['P(Congestion)']} ({p['congested_hours']:,} of {p['n_rows']:,} hours) |
| P(Clear weather) | {p['P(Clear)']} |
| P(Congestion AND Clear) | {p['P(Congestion AND Clear)']} |
| P(Clear given Congestion) | {p['P(Clear | Congestion)']} |
| P(High temp > 292 K given Congestion) | {p['P(High temp | Congestion)']} (vs. P(High temp) = {p['P(High temp)']}) |
| P(Congestion) x P(Clear) | {p['P(Congestion) x P(Clear)']} |
| Difference from P(Congestion AND Clear) | {p['independence_difference']} |
| P(Congestion given Clear) | {p['P(Congestion | Clear)']} |
| P(Congestion given Clouds) | {p['P(Congestion | Clouds)']} |
| Odds of congestion, clear | {p['odds_clear']} |
| Odds of congestion, cloudy | {p['odds_clouds']} |
| **Odds ratio, clear vs cloudy** | **{p['odds_ratio_clear_vs_clouds']}** (95% CI {p['odds_ratio_95ci'][0]}–{p['odds_ratio_95ci'][1]}) |
| Chi-square test, congestion vs clear | chi² = {p['chi2_congestion_vs_clear']}, p = {p['chi2_p_value']:.2e} |

### Confounding check: time of day

Clear-sky hours are concentrated at night ({results['share_of_clear_hours_at_night']:.0%} of clear hours fall outside 07:00–18:00),
when traffic is low anyway. Restricting to daytime hours (07:00–18:00):

| Quantity | Daytime value |
|---|---|
| P(Congestion given Clear) | {results['probability_daytime_7_to_18']['P(Congestion | Clear)']} |
| P(Congestion given Clouds) | {results['probability_daytime_7_to_18']['P(Congestion | Clouds)']} |
| Odds ratio, clear vs cloudy | {results['probability_daytime_7_to_18']['odds_ratio_clear_vs_clouds']} (95% CI {results['probability_daytime_7_to_18']['odds_ratio_95ci'][0]}–{results['probability_daytime_7_to_18']['odds_ratio_95ci'][1]}) |

Sensitivity results on unique hours without 0 K readings are in `results.json`.
"""
    (OUT_DIR / "results.md").write_text(md)
    logger.info("Wrote results.json and results.md to %s", OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
