---
title: "Part 1 – Data Analytics Insights Report"
subtitle: "Smart City Traffic Intelligence: westbound I-94, Minneapolis–St Paul"
---

**Audience:** City Smart Mobility team. **Data:** 48,204 hourly records,
Oct 2012 – Sep 2018 (40,575 distinct hours). **Methods:** SQLite queries,
descriptive statistics, correlation, probability and a Power BI dashboard. All
numbers can be reproduced from `sql/`, `statistics/` and `powerbi/`.

## 1. Key findings

**1. Traffic follows the clock more than the weather.** Volume rises from about
400 vehicles/hour at 03:00 to a morning peak at 07:00 (4,880) and an afternoon
peak at **16:00 (5,798, 2017)**. Volume stays above 4,000 from 06:00 to 18:00.
Hour of day is the strongest single driver in every analysis that follows.

**2. Year totals show sensor coverage, not demand.** Total volume swings from
24.1 M (2013) to 14.7 M (2014, −39%) to 11.7 M (2015, −20%), then rebounds to
25.0 M (2016, +114%) and 29.4 M (2017, +18%). These swings match how many
hours were recorded: 2014 is 51% covered and 2015 only 41%, because of a data
gap from Aug 2014 to Jun 2015. The **average per recorded hour is stable at
3,194–3,377**. 2017 is the busiest year (3,377/hour, +5.7% on 2016), which
suggests a real but modest rise in demand. *Implication:* report traffic as a
rate per hour, and fix gaps in sensor coverage before comparing years.

**3. Holidays cut traffic sharply, whatever the temperature.** Labor Day
averaged 18–22 °C in 2015–2017. 2017 was about 4 °C cooler than 2015 and 2016,
but traffic was still 28–34% below a normal Monday. New Year's Day was 6 °C
warmer in 2017 (−1.3 °C, observed on Mon 2 Jan) than in 2016 (−6.1 °C), and
traffic was 39–49% below normal. New Year's Day 2015 is missing from the data.
The year-on-year temperature changes have no visible effect on traffic. The
holiday itself is what changes demand.

**4. Volume is highly variable.** Mean 3,260, median 3,380, standard
deviation 1,987 (variance 3.95 M), range 0–7,280, coefficient of variation 61%.
The distribution is two-humped (night versus day) rather than bell-shaped,
so a single "average hour" is misleading. Planning should use hour-of-day
profiles.

**5. Temperature has only a weak positive link to traffic** (Pearson
r = 0.13, r² = 0.017, so temperature explains under 2% of the variation). The
link is statistically significant only because the sample is very large. Warm
hours are mostly daytime and summer hours, so time of day is a confounder.
Correlation is not causation: heat does not create trips.

## 2. Congestion and weather (congestion = more than 5,500 vehicles/hour)

| Measure | Value |
|---|---|
| P(Congestion) | 0.147 (7,100 hours) |
| P(Clear) | 0.278 |
| P(Congestion ∩ Clear) | 0.0366 vs. P(C)·P(Clear) = 0.0409 |
| P(Clear given Congestion) | 0.248 |
| P(High temp > 292 K given Congestion) | 0.263 (vs. 0.244 overall) |
| Odds ratio of congestion, clear vs cloudy | **0.74** (95% CI 0.69–0.79) |

Clear and cloudy weather are **not strictly independent of congestion**: the
joint probability is 0.004 below the product, and chi² = 35.9, p < 0.001.
However, the effect mostly reflects time of day: **57% of clear hours are at
night**. Looking only at 07:00–18:00, the odds ratio moves to **0.92**
(0.85–0.99). Weather on its own has only a small effect on whether congestion
happens. High temperature raises the chance of congestion only a little
(0.263 vs 0.244).

## 3. Dashboard highlights (Power BI)

- KPIs: 48,204 hours analysed · average 3,260 vehicles/hour · average 8.1 °C.
- **Weather:** Clouds have the highest average (3,618). Squall has the lowest
  (2,062), but only 4 hours are recorded, so it is not reliable. The gap is
  1,557. Among common conditions, Fog is lowest (2,704), a gap of 915.
- **Temperature:** traffic is highest at 25–35 °C (4,400–4,800/hour). The 10
  readings at 0 K are sensor errors and are excluded.
- **Data quality:** there are no true nulls (holiday uses the text "None"). We
  found 17 duplicate rows, 7,629 repeated hours (multiple weather tags), 10
  zero-Kelvin readings and one rain reading of 9,831 mm. All are cleaned in
  Part 2.

## 4. Recommendations for the mobility team

1. **Target the 06:00–09:00 and 15:00–18:00 windows** for signal timing,
   ramp metering and incident response. This is when congestion risk is
   concentrated.
2. **Encourage flexible commuting.** Moving trips to 10:00–14:00 or after
   19:00 uses spare capacity of 1,000–3,000 vehicles/hour.
3. **Plan holiday operations separately.** Demand falls 30–50%, which makes
   holidays good days for maintenance work.
4. **Treat weather as a secondary signal.** Use it for safety messages, such
   as fog and snow alerts, rather than as the main predictor of congestion.
5. **Fix data quality at the source.** Close coverage gaps and validate
   sensor readings (0 K, extreme rain) before using the data for trend
   reporting or AI models. Part 2 builds this into an automated pipeline.
