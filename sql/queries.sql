-- Five questions about French electricity demand, using the demand_hourly view.
-- hour_utc is stored in UTC. Calendar questions use Paris time.

\echo '1. Average demand per year'
SELECT extract(year FROM hour_utc AT TIME ZONE 'Europe/Paris') AS year,
       round(avg(consumption_mw)) AS avg_mw
FROM demand_hourly
GROUP BY year
ORDER BY year;

\echo '2. The 10 hours with the highest demand, in Paris time'
SELECT hour_utc AT TIME ZONE 'Europe/Paris' AS paris_time,
       round(consumption_mw) AS mw
FROM demand_hourly
ORDER BY consumption_mw DESC
LIMIT 10;

\echo '3. Weekday and weekend demand by month (last 12 months)'
SELECT date_trunc('month', t)::date AS month,
       round(avg(consumption_mw) FILTER (WHERE extract(isodow FROM t) < 6))  AS weekday_mw,
       round(avg(consumption_mw) FILTER (WHERE extract(isodow FROM t) >= 6)) AS weekend_mw
FROM (SELECT hour_utc AT TIME ZONE 'Europe/Paris' AS t, consumption_mw FROM demand_hourly) AS d
GROUP BY month
ORDER BY month DESC
LIMIT 12;

\echo '4. Each hour against the same hour one week earlier (latest 24)'
-- A join on the exact time, not LAG(168): four hours are missing, so 168 rows back is not always one week.
SELECT d.hour_utc,
       round(d.consumption_mw) AS actual_mw,
       round(w.consumption_mw) AS week_earlier_mw,
       round(abs(d.consumption_mw - w.consumption_mw)) AS abs_error_mw
FROM demand_hourly AS d
JOIN demand_hourly AS w ON w.hour_utc = d.hour_utc - interval '168 hours'
ORDER BY d.hour_utc DESC
LIMIT 24;

\echo '5. Monthly percentage error: one week earlier against RTE forecast (last 12 months)'
WITH compared AS (
    SELECT date_trunc('month', d.hour_utc AT TIME ZONE 'Europe/Paris')::date AS month,
           d.consumption_mw  AS actual,
           w.consumption_mw  AS week_earlier,
           d.rte_forecast_mw AS rte
    FROM demand_hourly AS d
    JOIN demand_hourly AS w ON w.hour_utc = d.hour_utc - interval '168 hours'
    WHERE d.rte_forecast_mw IS NOT NULL
)
SELECT month,
       round(100 * avg(abs(actual - week_earlier) / actual), 2) AS week_earlier_mape,
       round(100 * avg(abs(actual - rte) / actual), 2)          AS rte_mape
FROM compared
GROUP BY month
ORDER BY month DESC
LIMIT 12;
