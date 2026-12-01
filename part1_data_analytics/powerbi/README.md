# Part 1, Task 4 – Power BI Traffic Intelligence Dashboard

Power BI Desktop runs only on Windows, so this folder holds everything needed
to build the dashboard in about 20 minutes, plus the expected numbers so the
finished dashboard can be checked.

| File | What it is |
|---|---|
| `power_query.m` | All Power Query steps for Task 4.1 (paste into the Advanced Editor) |
| `dax_measures.dax` | Measures for the KPI cards and visuals |
| `dashboard_answers.py` | Recomputes every number the dashboard should show |
| `dashboard_answers.json` | Output of the script above |
| `preview/` | Preview images of visuals A–D |
| `Traffic_Dashboard.pbix` | **Add this file after building the dashboard** |

## Step-by-step build

1. **Load the data.** Home → Get data → Blank query → Advanced Editor. Paste
   `power_query.m`, set `FilePath` to the CSV location, click Done and rename
   the query `Traffic`. Close & Apply.
2. **Check data quality (Task 4.1).** In Power Query, View → tick *Column
   quality*, *Column distribution* and *Column profile* (set profiling to
   "entire data set" in the status bar). Take a screenshot for the report.
3. **Add measures.** Modeling → New measure, once for each measure in
   `dax_measures.dax`.
4. **Sort the category.** Select `Traffic Category` → Column tools → Sort by
   column → `Category Order`.
5. **Build the visuals (Task 4.2):**
   - **A. Daily trends:** Line chart. X-axis `Date` (use the date, not the
     hierarchy). Y-axis `Avg Traffic`. Legend `Year`. Filter pane: `Year` is
     2015, 2016, 2017.
   - **B. Hourly pattern 2017:** Clustered column chart. X-axis `Hour`
     (set to Categorical). Y-axis `Avg Traffic`. Filter: `Year` = 2017.
   - **C. Weather impact:** Clustered bar chart. Y-axis `weather_main`. X-axis
     `Avg Traffic`. Sort descending. Add a card with `Weather Gap (Max - Min)`.
   - **D. Temperature vs traffic:** Scatter chart. X-axis `Temperature (C)`
     (*Don't summarize*). Y-axis `traffic_volume` (*Don't summarize*). Under
     Values add `date_time` so each hour is a point.
6. **KPI cards (Task 4.3):** three cards with `Total Hours Analysed`,
   `Avg Traffic`, `Avg Temperature (C)`.
7. **Slicers (Task 4.3):** `Hour` (as a *Between* slider), `weather_main`
   (list), `Traffic Category` (list or buttons).
8. Add a title, save as `Traffic_Dashboard.pbix` in this folder, and commit.

## Expected results (whole dataset, no slicers applied)

### 4.1 Data quality

| Check | Result |
|---|---|
| Rows × columns | **48,204 × 9** (16 columns after the Power Query steps) |
| Null / missing values | **0 true nulls.** `holiday` uses the text "None" for non-holiday rows (48,143 rows); only 61 rows name a holiday, and only on the midnight hour |
| Data types | `date_time` arrives as text and must be set to Date/Time; `temp` and the rain/snow columns are decimals; `traffic_volume` and `clouds_all` are whole numbers |
| Impossible values | 10 rows with temp = 0 K (−273 °C, sensor error, set to blank in °C); 1 row with rain_1h = 9,831 mm |
| Duplicates | 17 exact duplicate rows; 7,629 repeated timestamps (same hour listed with several weather conditions) |
| Traffic Category | Low 31,237 · Medium 9,867 · High 7,100 |

### 4.3 KPI cards

| Card | Value |
|---|---|
| Total hours analysed | **48,204** records (40,575 distinct hours) |
| Average traffic volume | **3,259.8** vehicles/hour |
| Average temperature | **8.11 °C** (0 K errors excluded) |

### A. Daily trends 2015–2017

Average of daily averages: 2015 **3,233**, 2016 **3,199**, 2017 **3,348**
vehicles/hour. 2015 has data only from late June, because of a gap in the
sensor data. Daily lines dip sharply on holidays and on Saturdays and Sundays.

### B. Hourly pattern 2017

Peak at **16:00 (5,798)**, with a morning peak at 07:00 (4,880). Lowest at
**03:00 (382)**. Traffic is above 4,000 vehicles/hour from 06:00 to 18:00.

### C. Weather impact

| | Weather | Avg traffic |
|---|---|---|
| Highest | **Clouds** | 3,618.4 |
| Lowest | **Squall** | 2,061.8 (only 4 hours, so not reliable) |
| Difference | | **1,556.7** |
| Lowest ignoring rare conditions (<100 h) | Fog | 2,703.7 (difference from Clouds: 914.7) |

### D. Temperature vs traffic

There is no strong straight-line relationship (Pearson r = 0.13). Traffic is
highest in the **25–35 °C** range (avg 4,404–4,781), mainly because warm hours
are daytime hours. Outliers are the 10 rows at 0 K, which appear at −273 °C and
should be excluded. The plot also shows 60 hours with fewer than 100 vehicles,
caused by sensor outages or road closures.
