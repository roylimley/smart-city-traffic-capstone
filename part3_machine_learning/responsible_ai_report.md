---
title: "Responsible AI Report: Bias, Fairness, Governance and Sustainability"
subtitle: "Smart City Traffic Intelligence – Part 3, Task 7"
---

## 1. Bias and fairness

### 1.1 Sampling and coverage limitations

- **One sensor, one direction.** All data comes from a single westbound I-94
  station between Minneapolis and St Paul. The models describe that point,
  not the city's network. Neighbourhoods without freeway sensors, and people
  who walk, cycle or take transit, are not represented. Decisions based only
  on this data would favour freeway car commuters.
- **Uneven time coverage.** Coverage by year ranges from 24% (2012) to 99%
  (2017). There is a gap from Aug 2014 to Jun 2015, and 646 days are
  incomplete. Some months and seasons carry more weight than others, and
  year totals are not comparable (Part 1).
- **Few rare events.** Holidays (about 3% of hours), squalls (4 hours),
  smoke (20 hours) and severe storms are rare. Estimates for them are noisy.
- **Weather is approximate.** One weather tag per hour is chosen (the most
  severe when several were logged). Cloud-cover encoding changes over the
  years, for example 0% versus 1% for clear skies. The monitoring job showed
  this as drift in 2018.
- **Sensor errors.** We found 10 impossible 0 K temperatures, one rain reading
  of 9,831 mm and some near-zero daytime volumes. These were imputed or
  flagged, but similar errors may remain undetected.

### 1.2 Proxy labels and their risks

- **`high_risk` is not accident risk.** It is defined as high or severe
  congestion together with severe or low-visibility weather. The classifier's
  very high scores (F1 0.96, ROC AUC 0.999) only show that it can rebuild a
  rule we wrote. Weather is an input and also half of the label, and volume
  is predictable from time of day. The scores say nothing about predicting
  crashes.
- **Risks if misused:**
  - The model could put patrols or warnings in the wrong places, because
    real crashes also happen in light traffic and good weather, for example
    speeding at night.
  - It could create false confidence, because the metrics look excellent.
  - It could reinforce a feedback loop if enforcement data is later used for
    labelling.
- **The quartile congestion category** is relative to this sensor's own
  history. "Severe" here means the top 25% of hours, not a level-of-service
  standard.
- **Before real use:** the proxy must be replaced with real crash records,
  such as Minnesota crash data, and the model re-validated.

### 1.3 How errors are distributed (test year 2017)

Production regression model, overall MAE 238 vehicles/hour
(`results/error_by_segment.csv`):

| Group | MAE | Daytime error % | Comment |
|---|---|---|---|
| Weekday | 208 | 5.0% | best served |
| Weekend | 281 | 9.6% | 1.3× overall |
| **Holiday** | **508** | **23.4%** | **2.1× overall**: few training examples, and each holiday behaves differently |
| Morning peak (06–09) | 332 | 9.8% | errors largest when decisions matter most |
| Night | 100 | – | small absolute errors |
| Severe weather (snow/storm) | 281 | 9.8% | worse than clear or cloudy (237) |
| Winter | 275 | 8.8% | vs spring 204 |

For the proxy risk classifier, recall is 0.98 on weekdays but **0.88 on
weekends**, and only **0.46 in the evening (19–23 h)**. Evening high-risk
hours are rare (37 in 2017), so the model mostly misses them.

**Implications.** The system is least reliable on holidays, in winter and
severe weather, in the morning peak and on weekend evenings. Those are the
situations where traffic managers most need good information. Mitigations:

- Report errors per segment, not only overall.
- Add holiday-specific features (days to holiday, holiday type) and more
  years of data.
- Set a separate decision threshold for evening and weekend risk.
- Keep a human in the loop for holiday and storm operations.

## 2. Governance and sustainability

### 2.1 Oversight before the model is trusted

1. **Accountable owner and purpose.** A named team owns the models. Their
   use is limited to advisory travel-timing information and capacity
   planning. They are not used for enforcement or for decisions about
   individuals.
2. **Validation gate.** A model can be promoted only if it beats the current
   production model on out-of-time data and on every segment in §1.3. This is
   what the model registry's candidate → production stages record.
3. **Data protection.** The data is aggregate, with no personal information.
   If it is ever combined with GPS or camera data, a data-protection impact
   assessment and the PDPA/GDPR-style rules on minimising and retaining data
   would apply.
4. **Transparency.** SHAP explanations are published with predictions.
   Recommendations state that they are based on historical patterns and give
   the model version. The proxy nature of the risk score is always disclosed,
   as in the API's `note` field.
5. **Monitoring and fallback.**
   - Run the PASS/ALERT job every month.
   - Any ALERT triggers a review within a set time. In 2018, January (MAE
     1.29×) and April (1.45×, in an unusually cold month with a mid-April storm that the anomaly detector also flagged) needed
     review.
   - If the model is unavailable, the system falls back to historical
     hourly averages, which is what the CLI's `recommend` command uses.
6. **Equity review.** Each quarter, check that recommendations do not only
   help people with flexible working hours. Pair them with transit and
   active-travel options.

### 2.2 Environmental and resource trade-offs

- **Small models are enough.** Gradient boosting trains in under 2 seconds on
  a laptop CPU and matches or beats the neural network (MAE 238 vs 259). The
  random forest is the same accuracy but 14 MB on disk versus 1 MB. We
  therefore deploy the smallest model that performs best, rather than a GPU
  deep-learning or LSTM model with no proven gain.
- **Explainability has a compute cost.** Permutation SHAP evaluated the
  network about 1 million times for 300 rows. Explanations should be
  computed on samples or on a schedule, not for every request.
- **Retraining cadence.** Retraining monthly costs seconds of CPU. The larger
  footprint is data storage and always-on serving, so the API should
  scale to zero when idle.
- **Wider effect.** The aim is to move trips out of peak hours. If it
  works, it cuts stop-and-go emissions. But if more road capacity at peak
  simply attracts more car trips (induced demand), the environmental gain
  shrinks. Impact should be measured with before-and-after studies, not
  assumed.
