-- =====================================================================
-- Part 1, Task 1: SQL-based traffic analysis (SQLite)
-- Run with:  python part1_data_analytics/sql/run_sql_analysis.py
-- Each query starts with a "-- name:" line so the runner can save its
-- result to sql/results/<name>.csv
--
-- Tables (created by run_sql_analysis.py):
--   traffic_raw    : the CSV loaded exactly as delivered (48,204 rows)
--   traffic_hourly : VIEW with one row per hour (first record kept when the
--                    same hour appears several times with different weather)
-- =====================================================================

-- ---------------------------------------------------------------------
-- 1.1 Verify the load
-- ---------------------------------------------------------------------
-- name: 01_row_count
SELECT COUNT(*) AS total_rows,
       COUNT(DISTINCT date_time) AS distinct_hours,
       MIN(date_time) AS first_record,
       MAX(date_time) AS last_record
FROM traffic_raw;

-- name: 02_sample_rows
SELECT * FROM traffic_raw LIMIT 5;

-- name: 03_null_and_value_checks
SELECT SUM(CASE WHEN temp IS NULL THEN 1 ELSE 0 END)            AS null_temp,
       SUM(CASE WHEN traffic_volume IS NULL THEN 1 ELSE 0 END)  AS null_volume,
       SUM(CASE WHEN temp = 0 THEN 1 ELSE 0 END)                AS temp_zero_kelvin,
       SUM(CASE WHEN rain_1h > 100 THEN 1 ELSE 0 END)           AS rain_over_100mm,
       SUM(CASE WHEN holiday <> 'None' THEN 1 ELSE 0 END)       AS holiday_rows
FROM traffic_raw;

-- ---------------------------------------------------------------------
-- 1.2 Annual traffic trends 2012-2017
-- Coverage differs a lot by year (2012 starts in October; there is a
-- large gap from Aug 2014 to Jun 2015), so totals are shown next to
-- hours covered and the average volume per hour.
-- ---------------------------------------------------------------------
-- name: 04_yearly_totals
WITH yearly AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           SUM(traffic_volume)                        AS total_volume_raw_rows,
           COUNT(*)                                   AS raw_rows
    FROM traffic_raw
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY year
),
yearly_hourly AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           SUM(traffic_volume)                        AS total_volume,
           COUNT(*)                                   AS hours_covered,
           ROUND(AVG(traffic_volume), 1)              AS avg_volume_per_hour
    FROM traffic_hourly
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY year
)
SELECT h.year,
       y.total_volume_raw_rows,
       h.total_volume                                             AS total_volume_unique_hours,
       h.total_volume - LAG(h.total_volume) OVER (ORDER BY h.year) AS change_vs_prev_year,
       ROUND(100.0 * (h.total_volume - LAG(h.total_volume) OVER (ORDER BY h.year))
             / LAG(h.total_volume) OVER (ORDER BY h.year), 1)       AS pct_change_vs_prev_year,
       CASE WHEN h.total_volume > LAG(h.total_volume) OVER (ORDER BY h.year) THEN 'Increase'
            WHEN h.total_volume < LAG(h.total_volume) OVER (ORDER BY h.year) THEN 'Decrease'
            ELSE '-' END                                          AS direction,
       h.hours_covered,
       ROUND(100.0 * h.hours_covered /
             ((julianday(printf('%d-12-31 23:00:00', h.year)) -
               julianday(printf('%d-01-01 00:00:00', h.year))) * 24 + 1), 1) AS pct_of_year_covered,
       h.avg_volume_per_hour,
       ROUND(h.avg_volume_per_hour - LAG(h.avg_volume_per_hour) OVER (ORDER BY h.year), 1) AS avg_change_vs_prev_year
FROM yearly_hourly h JOIN yearly y USING (year)
ORDER BY h.year;

-- name: 05_monthly_coverage
SELECT strftime('%Y-%m', date_time) AS month,
       COUNT(*)                     AS hours_covered,
       ROUND(AVG(traffic_volume),0) AS avg_volume
FROM traffic_hourly
GROUP BY month
ORDER BY month;

-- ---------------------------------------------------------------------
-- 1.3 Temperature around New Year's Day and Labor Day, 2015-2017
-- In the source data the holiday name only appears on the midnight row,
-- so the holiday DATE is taken from that row and every hour of that date
-- is used. New Year's Day 2017 fell on a Sunday and the dataset labels the
-- observed holiday (Mon 2 Jan 2017). New Year's Day 2015 is inside the
-- data gap and is reported as missing.
-- ---------------------------------------------------------------------
-- name: 06_holiday_temperature
WITH holiday_dates AS (
    SELECT DISTINCT holiday, date(date_time) AS holiday_date
    FROM traffic_raw
    WHERE holiday IN ('New Years Day', 'Labor Day')
)
SELECT d.holiday,
       CAST(strftime('%Y', d.holiday_date) AS INTEGER) AS year,
       d.holiday_date,
       COUNT(t.date_time)                       AS hours_recorded,
       ROUND(AVG(t.temp), 2)                    AS avg_temp_k,
       ROUND(AVG(t.temp) - 273.15, 1)           AS avg_temp_c,
       ROUND(MIN(t.temp) - 273.15, 1)           AS min_temp_c,
       ROUND(MAX(t.temp) - 273.15, 1)           AS max_temp_c,
       ROUND(AVG(t.traffic_volume), 0)          AS avg_hourly_volume,
       SUM(t.traffic_volume)                    AS total_volume
FROM holiday_dates d
JOIN traffic_hourly t ON date(t.date_time) = d.holiday_date
GROUP BY d.holiday, d.holiday_date
ORDER BY d.holiday, d.holiday_date;

-- name: 07_holiday_vs_normal_day_same_weekday
-- Context: average volume on the holiday vs. the average for the same
-- weekday in the same year (non-holiday dates).
WITH holiday_dates AS (
    SELECT DISTINCT holiday, date(date_time) AS holiday_date
    FROM traffic_raw
    WHERE holiday IN ('New Years Day', 'Labor Day')
),
daily AS (
    SELECT date(date_time) AS d, strftime('%w', date_time) AS dow,
           strftime('%Y', date_time) AS yr, AVG(traffic_volume) AS avg_vol
    FROM traffic_hourly GROUP BY d
)
SELECT h.holiday, h.holiday_date,
       ROUND(hd.avg_vol, 0) AS holiday_avg_volume,
       ROUND(AVG(n.avg_vol), 0) AS same_weekday_avg_volume,
       ROUND(100.0 * (hd.avg_vol - AVG(n.avg_vol)) / AVG(n.avg_vol), 1) AS pct_difference
FROM holiday_dates h
JOIN daily hd ON hd.d = h.holiday_date
JOIN daily n  ON n.dow = hd.dow AND n.yr = hd.yr
             AND n.d NOT IN (SELECT holiday_date FROM holiday_dates)
GROUP BY h.holiday, h.holiday_date
ORDER BY h.holiday, h.holiday_date;

-- ---------------------------------------------------------------------
-- Task 2 support: descriptive statistics in SQL (raw rows)
-- (median and correlation are computed in statistics/stats_probability.py)
-- ---------------------------------------------------------------------
-- name: 08_descriptive_stats_sql
SELECT COUNT(*)                                        AS n,
       ROUND(AVG(traffic_volume), 2)                   AS mean,
       MIN(traffic_volume)                             AS min,
       MAX(traffic_volume)                             AS max,
       MAX(traffic_volume) - MIN(traffic_volume)       AS range,
       ROUND(SUM((traffic_volume - (SELECT AVG(traffic_volume) FROM traffic_raw)) *
                 (traffic_volume - (SELECT AVG(traffic_volume) FROM traffic_raw)))
             / (COUNT(*) - 1), 2)                      AS sample_variance
FROM traffic_raw;

-- ---------------------------------------------------------------------
-- Task 3 support: congestion counts (congestion = volume > 5,500)
-- ---------------------------------------------------------------------
-- name: 09_congestion_by_weather
SELECT weather_main,
       COUNT(*)                                                  AS hours,
       SUM(CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END)    AS congested_hours,
       ROUND(AVG(CASE WHEN traffic_volume > 5500 THEN 1.0 ELSE 0 END), 4) AS p_congestion,
       ROUND(AVG(traffic_volume), 0)                             AS avg_volume
FROM traffic_raw
GROUP BY weather_main
ORDER BY avg_volume DESC;

-- name: 10_hourly_profile
SELECT CAST(strftime('%H', date_time) AS INTEGER) AS hour,
       ROUND(AVG(traffic_volume), 0) AS avg_volume,
       ROUND(AVG(CASE WHEN traffic_volume > 5500 THEN 1.0 ELSE 0 END), 3) AS p_congestion
FROM traffic_hourly
GROUP BY hour ORDER BY hour;
