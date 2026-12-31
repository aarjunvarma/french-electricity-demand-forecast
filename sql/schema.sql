-- cons-def has a reading every 30 minutes, tr (recent data) every 15 minutes.
DROP VIEW IF EXISTS demand_hourly;
DROP TABLE IF EXISTS demand_raw;
CREATE TABLE demand_raw (
    ts              timestamptz PRIMARY KEY,
    consumption_mw  integer NOT NULL,
    rte_forecast_mw integer            -- RTE's day-ahead forecast: a benchmark, never a model input
);
CREATE TEMP TABLE staging (LIKE demand_raw);

\copy staging FROM '/data/cons-def.csv' WITH (FORMAT csv, DELIMITER ';', HEADER true)
-- The source repeats a few timestamps at the spring clock change, with different values: average them.
INSERT INTO demand_raw
SELECT ts, round(avg(consumption_mw)), round(avg(rte_forecast_mw)) FROM staging GROUP BY ts;
TRUNCATE staging;

-- where the two files overlap, keep the consolidated value
\copy staging FROM '/data/tr.csv' WITH (FORMAT csv, DELIMITER ';', HEADER true)
INSERT INTO demand_raw SELECT * FROM staging ON CONFLICT (ts) DO NOTHING;

CREATE VIEW demand_hourly AS
SELECT date_trunc('hour', ts) AS hour_utc,
       avg(consumption_mw)    AS consumption_mw,
       avg(rte_forecast_mw)   AS rte_forecast_mw,
       count(*)               AS readings
FROM demand_raw
GROUP BY 1;

SELECT count(*) AS hours, min(hour_utc), max(hour_utc) FROM demand_hourly;
