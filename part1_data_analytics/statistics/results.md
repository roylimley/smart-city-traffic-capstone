# Part 1 – Statistics and probability results

Source: `data/raw/Metro_Interstate_Traffic_Volume.csv` as delivered (48,204 rows).
Re-generate with `python part1_data_analytics/statistics/stats_probability.py`.

## Task 2.1 Traffic volume statistics

| Statistic | Value |
|---|---|
| Mean | 3,259.82 vehicles/hour |
| Median | 3,380 |
| Standard deviation (sample) | 1,986.86 |
| Variance (sample) | 3,947,615.32 |
| Range | 7,280 (min 0, max 7,280) |
| Interquartile range | 3,740 (Q1 1,193, Q3 4,933) |
| Coefficient of variation | 61.0% |
| Skewness | -0.089 |

## Task 2.2 Correlation: temperature vs traffic volume

| Measure | All rows | Without the 10 impossible 0 K rows |
|---|---|---|
| Pearson r | 0.1303 | 0.1323 |
| r² (share of variance explained) | 0.017 | 0.0175 |
| Spearman rho | 0.1329 | 0.1326 |
| p-value (Pearson) | 1.64e-181 | 4.71e-187 |

## Task 3 Probability (congestion = volume > 5,500)

| Quantity | Value |
|---|---|
| P(Congestion) | 0.1473 (7,100 of 48,204 hours) |
| P(Clear weather) | 0.2778 |
| P(Congestion AND Clear) | 0.0366 |
| P(Clear given Congestion) | 0.2483 |
| P(High temp > 292 K given Congestion) | 0.263 (vs. P(High temp) = 0.2438) |
| P(Congestion) x P(Clear) | 0.0409 |
| Difference from P(Congestion AND Clear) | -0.0043 |
| P(Congestion given Clear) | 0.1317 |
| P(Congestion given Clouds) | 0.1709 |
| Odds of congestion, clear | 0.1516 |
| Odds of congestion, cloudy | 0.2062 |
| **Odds ratio, clear vs cloudy** | **0.7354** (95% CI 0.6887–0.7852) |
| Chi-square test, congestion vs clear | chi² = 35.92, p = 2.06e-09 |

### Confounding check: time of day

Clear-sky hours are concentrated at night (57% of clear hours fall outside 07:00–18:00),
when traffic is low anyway. Restricting to daytime hours (07:00–18:00):

| Quantity | Daytime value |
|---|---|
| P(Congestion given Clear) | 0.2589 |
| P(Congestion given Clouds) | 0.2758 |
| Odds ratio, clear vs cloudy | 0.9172 (95% CI 0.8505–0.9891) |

Sensitivity results on unique hours without 0 K readings are in `results.json`.
