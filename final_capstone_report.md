---
title: "Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility"
subtitle: "Final Capstone Report – AI, ML and Data Science Programme"
---

**Data:** Metro Interstate Traffic Volume. There are 48,204 hourly records of
westbound I-94 traffic between Minneapolis and St Paul, from Oct 2012 to Sep
2018, with weather and US holiday information. **Repository:** each part has
its own folder and README, and every number in this report can be
regenerated from the code.

**Accident data:** no real accident dataset was sourced. Part 3
classification uses a documented **proxy** risk label (§3.1).

# Executive summary

- **Time drives traffic; weather adjusts it.** Hour of day explains about
  72% of the neural network's predictions and day type about 19%, while
  weather and temperature explain only about 5%. Weekday peaks at 07:00 and
  16:00 are congested (more than 5,500 vehicles/hour) in about 90–95% of
  Tuesday–Thursday hours. Weekends almost never reach congestion.
- **The data needs engineering before it can be trusted.** We found 17 exact
  duplicates, 7,612 repeated hours, 10 zero-Kelvin readings, a 9,831 mm rain
  reading, a 10-month coverage gap and changes in how cloud cover is encoded.
  The Part 2 pipeline handles all of these with an auditable log.
- **Volume can be forecast accurately from calendar and weather alone.**
  Gradient boosting achieves MAE 238 vehicles/hour and R² 0.965 on the unseen
  year 2017. It is the smallest, fastest and best model, so it is in
  production behind a Flask API.
- **The recommender turns forecasts into advice.** For example: "For a
  weekday journey, travel between 8 and 9 PM, which has about 54% less
  traffic than 4–5 PM."
- **Monitoring works, and it found something real.** The monitoring flagged
  error drift in January and April 2018 (storms and unusual cold) and a
  cloud-cover encoding change. Simulated sensor faults and demand shifts
  correctly raised ALERTs.
- **Main risks:** a single sensor; the proxy risk label; and errors twice as
  large on holidays.

# Part 1 – Data analytics

| Task | Key result |
|---|---|
| 1.1 Load | SQLite: 48,204 rows, 40,575 distinct hours, Oct 2012 – Sep 2018 |
| 1.2 Annual trends | Totals (unique hours): 2013 24.1 M → 2014 14.7 M (−39%) → 2015 11.7 M (−20%) → 2016 25.0 M (+114%) → 2017 29.4 M (+18%). Swings follow **coverage** (2015 only 41% of hours). Average per hour is stable at 3,194–3,377; 2017 is the highest (+5.7% vs 2016) |
| 1.3 Holidays | Labor Day 2015/16/17: 22.2 / 21.9 / 18.1 °C. New Year's Day 2016/17: −6.1 / −1.3 °C (2015 missing). Traffic is 28–34% (Labor Day) and 39–49% (New Year) below a normal same weekday, whatever the temperature |
| 2.1 Statistics | Mean 3,259.8, median 3,380, SD 1,986.9, variance 3.95 M, range 0–7,280; bimodal distribution (night vs day) |
| 2.2 Correlation | Temperature vs volume r = 0.13 (r² = 0.017): weak positive. Confounded by time of day, so not causal |
| 3 Probability | P(C) = 0.147, P(Clear) = 0.278, P(C ∩ Clear) = 0.037, P(Clear given C) = 0.248, P(Hot given C) = 0.263. Not independent (0.037 vs 0.041, χ² p < 0.001). Odds ratio clear vs cloudy = 0.74, rising to **0.92 in daytime**: most of the "weather effect" comes from clear skies being common at night |
| 4 Power BI | KPIs: 48,204 hours, 3,259.8 veh/h, 8.1 °C. Clouds is the busiest condition (3,618) and Squall the quietest (2,062, n = 4); gap 1,557. Peak hour in 2017 is 16:00 (5,798) |

# Part 2 – Reproducible Python pipeline

`pipeline.py` loads the file with error handling and validates the schema
before doing anything else. It then cleans the data in seven separately
logged steps: standardising text, parsing dates, removing duplicates,
keeping one row per hour, copying holiday names to the whole day, imputing
impossible values with the median of the same calendar month (in a loop),
and flagging suspect volumes. The result is 40,575 clean hours.

`feature_engineering.py` adds 44 features, including:

- cyclical sin/cos encodings of hour, weekday and month;
- weather one-hot encodings, a severity score and a low-visibility flag;
- z-score and min-max scaled versions of continuous variables;
- a **quartile-based congestion target** (Q1 = 1,249, Q2 = 3,427, Q3 = 4,952;
  the thresholds are logged at DEBUG level).

Six Matplotlib figures and a five-command CLI (`query`, `peaks`, `compare`,
`recommend`, `day`) complete the part. Logging follows the brief: a
`getLogger(__name__)` logger per module, handlers only in the entry points,
the four levels used as defined, and no `print()` for status messages.

# Part 3 – Machine learning and AI

## 3.1 Supervised models (Task 1)

The feature set has 32 columns: time features, cyclical encodings, a holiday
flag and weather encodings. The split is by time: train Oct 2012 – Dec 2016,
test 2017, and 2018 held back for monitoring.

**Proxy label:** `high_risk` = High/Severe congestion **and** (snow,
thunderstorm or squall, **or** low visibility: mist, fog, haze or smoke).
About 9.7% of hours are positive.

| Classification (proxy risk) | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.950 | 0.704 | 0.970 | 0.816 | 0.991 |
| Random forest | 0.989 | 0.922 | 0.982 | 0.951 | 0.999 |
| **Hist. gradient boosting** | **0.991** | **0.956** | **0.967** | **0.961** | **0.999** |

| Regression (hourly volume) | MAE | RMSE | R² |
|---|---|---|---|
| Linear regression (baseline) | 798 | 1,025 | 0.733 |
| Random forest | 238 | 378 | 0.964 |
| **Hist. gradient boosting** | **238** | **374** | **0.965** |
| Neural network (Task 3) | 259 | 400 | 0.959 |

The tree ensembles reduce the linear baseline's error by 70%, because they
capture interactions such as "hour × workday" that a linear model cannot.
The classifier scores are high because the label is a rule built from the
same weather inputs plus predictable congestion. They show that the
workflow works, not that it can predict real accidents.

![Actual vs predicted traffic for one test week](part3_machine_learning/figures/regression_actual_vs_pred.png){width=95%}

## 3.2 Unsupervised learning (Task 2)

**K-means** clustering used hour (sin/cos), workday, weather severity,
temperature and volume. k = 4 was chosen by silhouette score. The silhouette
of 0.26 shows overlapping but useful groups:

| Cluster | Hours | Avg volume | % congested | Meaning |
|---|---|---|---|---|
| 1 | 13,446 | 5,337 | 41% | Workday daytime: the commuter demand to manage |
| 2 | 4,600 | 3,080 | 10% | Snow and severe-weather hours, any time: demand suppressed |
| 3 | 11,637 | 2,652 | 1% | Weekend and holiday daytime and evenings |
| 0 | 10,892 | 1,536 | 0% | Workday nights: spare capacity |

**Apriori association rules** were mined on time band, day type, weather
group and temperature band, predicting congestion level (support ≥ 1%,
confidence ≥ 60%; 96 rules). The rules with the highest lift:

- *Weekday + morning peak + 0–15 °C → Severe* (confidence 92%, lift 3.7):
  cool weekday mornings are almost always in the top traffic quartile.
- *Weekday + morning peak + mist/fog/haze → Severe* (confidence 90%, lift
  3.6): low visibility does not reduce commuting, so these are the hours with
  the highest proxy risk.
- *Weekend + night + below 0 °C → Low* (confidence 95%, lift 3.8): the
  safest time for maintenance work.

## 3.3 Deep learning with explainability (Task 3)

The model is a feed-forward **neural network** (MLP, 128-64-32 ReLU, Adam,
early stopping after 131 epochs) for demand prediction. It reaches MAE 259
and R² 0.959, close to but not better than gradient boosting. An LSTM was not
used: the gain from sequence modelling is uncertain, and the calendar
features already capture the periodic structure.

**SHAP** values were computed for the network on 300 test hours, using
permutation sampling. The values add up exactly to each prediction (error
0.0). Hour features account for **72%** of attributions, day type 19%,
season 4% and weather 5%. In the local example, a Monday at 07:00 was
predicted at 6,800 (actual 6,590). Hour added about 2,700 vehicles/hour to
the 3,323 baseline, and the workday flag added about 260.

![SHAP summary for the neural network](part3_machine_learning/figures/shap_summary_neural_network.png){width=100%}

## 3.4 Advanced technique (Task 4)

**MLflow experiment tracking** (primary choice).

- *Why:* it connects naturally to MLOps. It makes every result traceable to
  its parameters, data version and code.
- *How:* `tracking.py` wraps each training run. It logs parameters, metrics,
  tags (task, version, data hash) and the model, and registers the models as
  `traffic_volume_regressor` and `traffic_risk_classifier`.
- *Value:* models can be compared side by side in `mlflow ui`, any result can
  be reproduced, and promotion decisions are auditable.
- *Limitations:* the file store suits a single user, so a team would need a
  tracking server and database. In this build environment MLflow could not be
  installed, so the committed runs are in the equivalent JSON fallback, and
  the MLflow store is regenerated locally (`mlflow/README.md`).

**Self-supervised anomaly detection** (additional).

- An autoencoder (24 → 16 → 6 → 16 → 24) learned normal daily 24-hour
  profiles from 2012–2016 by reconstructing its own input, so no labels were
  needed.
- With a threshold at the 98th percentile of training error, it flagged
  **17 of 1,214 days**. They include 23–24 July 2016 (near-zero volume:
  closure or outage), 14–15 April 2018 (a spring snowstorm), and observed
  holidays such as 25 Dec 2016.
- *Value:* it automatically screens data quality and unusual events before
  retraining.
- *Limitations:* it needs complete days, and the threshold is a policy
  choice.

## 3.5 Recommendation system (Task 5)

The recommender works on timing, not routes, because the data covers one
corridor. It predicts every hour in the user's window with the production
model, adds a penalty for historical congestion probability, ranks windows
of 1–4 hours, and writes plain-language advice. Examples:

- *Weekday, Wed 3 Oct 2018, 06–20h:* "consider travelling between 8:00 PM and
  9:00 PM … about 2,940 vehicles/hour. Avoid 4–5 PM (about 6,441). The
  recommended window has about 54% less traffic."
- *Snowy weekday morning, 06–10h:* best is 10–11 AM. A safety note is added.
- *Christmas Day:* traffic is light all day, with the lowest volume at 8–9 AM.

The recommender is available as a CLI, a Python function and the API's
`/recommend` endpoint.

## 3.6 MLOps and deployment simulation (Task 6)

- **Versioning (6.1).** `models/model_registry.json` lists 7 model versions.
  Each entry has its file, training period, data hash, metrics and stage
  (production, archived or candidate). v3 gradient boosting is in
  production for both tasks.
- **Tracking (6.2).** MLflow, as in §3.4.
- **Deployment (6.3).** The Flask API has `/health`, `/predict/volume`,
  `/predict/risk`, `/recommend` and `/monitoring/status`. It validates input
  and returns HTTP 400 with a clear message on bad requests. A smoke test
  passed 10/10.
- **Monitoring (6.4).** Each 2018 month is compared with the same calendar
  month in history, using the Population Stability Index on 5 inputs and the
  MAE ratio against the same month of 2017.
- **Alerting (6.5).** The rules are designed to avoid alert fatigue. An ALERT
  is raised if the MAE ratio is above 1.25, the PSI is above 0.25 on hour or
  workday, or any PSI is above 0.5. Otherwise the status is PASS, with
  weather drift marked as "watch".
  - Real months: Jan (MAE 1.29×) and Apr (1.45×) show genuine error drift
    from storms and cold.
  - Cloud-cover PSI alerts revealed an **encoding change in the weather
    feed**. That feature should be fixed upstream or dropped.
  - The latest month, Sep 2018, is PASS.
  - Simulated tests: a +12 °C sensor bias gave ALERT (PSI 3.2), and +30%
    demand gave ALERT (MAE 4.4×).
  - Results are shown on `monitoring/monitoring_dashboard.html`.

## 3.7 Responsible and sustainable AI (Task 7)

See `part3_machine_learning/responsible_ai_report.pdf`. Its main points:

- **Coverage bias:** one sensor and one direction, with gaps between years.
- **Proxy-label risk:** the risk score must not be used to target
  enforcement.
- **Uneven errors:** holiday MAE is 508 (2.1× the overall MAE), winter and
  severe weather errors are higher, and evening risk recall is only 0.46.
- **Governance:** a named owner, promotion gates that require every segment
  to improve, published explanations, monthly monitoring with a fallback,
  and equity reviews.
- **Sustainability:** CPU-scale models were chosen over larger deep-learning
  models that showed no gain.

# Recommendations for the city

1. **Focus operations on weekday 06:00–09:00 and 15:00–18:00, Tuesday to
   Thursday.** These hours are congested about 90–95% of the time. Use ramp
   metering, incident response and messaging there first.
2. **Publish travel-timing advice** through the API, for example "leave
   after 19:00" or "10–11 AM". Pair it with employer flexible-hours schemes
   to move trips out of the peak.
3. **Schedule roadworks on weekend nights and holidays.** Holiday demand is
   30–50% below a normal day, and the association rules show weekend nights
   are low-congestion 90–95% of the time.
4. **Treat weather as a safety signal, not a demand signal.** Snow cuts
   daytime demand by about 8%, but low visibility at peak hours carries the
   highest proxy risk, so issue targeted alerts at those times.
5. **Invest in data before AI.** Add sensors on other corridors and in both
   directions, close coverage gaps, fix the weather-feed encoding, and obtain
   real crash records before any safety use.
6. **Operate the models under the governance in §3.7.** Run monitoring
   monthly, retrain when an ALERT is confirmed, and give holidays special
   handling.
