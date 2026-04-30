-- ============================================================
-- NHS A&E Performance Analysis — SQL Queries
-- Author: Hamza Khan
-- Database: SQLite (run via src/run_queries.py)
-- ============================================================


-- ────────────────────────────────────────────────────────────
-- 1. OVERVIEW: Key headline metrics
-- ────────────────────────────────────────────────────────────
SELECT
    COUNT(*)                                        AS total_attendances,
    ROUND(AVG(wait_time_mins), 1)                   AS avg_wait_mins,
    ROUND(AVG(los_mins), 1)                         AS avg_los_mins,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)      AS admission_rate_pct,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2) AS breach_rate_pct,
    ROUND(100.0 * SUM(left_without_seen) / COUNT(*), 2) AS lwbs_rate_pct
FROM ae_data;


-- ────────────────────────────────────────────────────────────
-- 2. PERFORMANCE BY HOSPITAL
-- ────────────────────────────────────────────────────────────
SELECT
    hospital,
    region,
    COUNT(*)                                            AS attendances,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct
FROM ae_data
GROUP BY hospital, region
ORDER BY breach_rate_pct DESC;


-- ────────────────────────────────────────────────────────────
-- 3. PERFORMANCE BY REGION
-- ────────────────────────────────────────────────────────────
SELECT
    region,
    COUNT(*)                                            AS attendances,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct
FROM ae_data
GROUP BY region
ORDER BY avg_wait_mins DESC;


-- ────────────────────────────────────────────────────────────
-- 4. ANNUAL TREND — are things getting better or worse?
-- ────────────────────────────────────────────────────────────
SELECT
    year,
    COUNT(*)                                            AS attendances,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct
FROM ae_data
GROUP BY year
ORDER BY year;


-- ────────────────────────────────────────────────────────────
-- 5. BUSIEST DAYS OF THE WEEK
-- ────────────────────────────────────────────────────────────
SELECT
    day_of_week,
    COUNT(*)                                            AS attendances,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct
FROM ae_data
GROUP BY day_of_week
ORDER BY attendances DESC;


-- ────────────────────────────────────────────────────────────
-- 6. TRIAGE CATEGORY BREAKDOWN
-- ────────────────────────────────────────────────────────────
SELECT
    triage_category,
    COUNT(*)                                            AS patients,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct
FROM ae_data
GROUP BY triage_category
ORDER BY triage_category;


-- ────────────────────────────────────────────────────────────
-- 7. AGE GROUP ANALYSIS
-- ────────────────────────────────────────────────────────────
SELECT
    age_group,
    COUNT(*)                                            AS patients,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct,
    ROUND(100.0 * SUM(left_without_seen) / COUNT(*), 2) AS lwbs_rate_pct
FROM ae_data
GROUP BY age_group
ORDER BY admission_rate_pct DESC;


-- ────────────────────────────────────────────────────────────
-- 8. ARRIVAL MODE — how patients arrive and outcomes
-- ────────────────────────────────────────────────────────────
SELECT
    arrival_mode,
    COUNT(*)                                            AS patients,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct
FROM ae_data
GROUP BY arrival_mode
ORDER BY admission_rate_pct DESC;


-- ────────────────────────────────────────────────────────────
-- 9. TOP 5 CHIEF COMPLAINTS BY VOLUME
-- ────────────────────────────────────────────────────────────
SELECT
    chief_complaint,
    COUNT(*)                                            AS patients,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins
FROM ae_data
GROUP BY chief_complaint
ORDER BY patients DESC
LIMIT 10;


-- ────────────────────────────────────────────────────────────
-- 10. HIGH RISK PATIENTS — elderly + ambulance + triage 1 or 2
--     (most likely to be admitted)
-- ────────────────────────────────────────────────────────────
SELECT
    hospital,
    COUNT(*)                                            AS high_risk_patients,
    ROUND(100.0 * SUM(admitted) / COUNT(*), 2)          AS admission_rate_pct,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins
FROM ae_data
WHERE age_group = 'Elderly'
  AND arrival_mode = 'Ambulance'
  AND triage_category IN (1, 2)
GROUP BY hospital
ORDER BY high_risk_patients DESC;


-- ────────────────────────────────────────────────────────────
-- 11. 4-HOUR BREACH RATE BY DEPARTMENT TYPE
-- ────────────────────────────────────────────────────────────
SELECT
    department,
    COUNT(*)                                            AS attendances,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins
FROM ae_data
GROUP BY department
ORDER BY breach_rate_pct DESC;


-- ────────────────────────────────────────────────────────────
-- 12. MONTHLY SEASONALITY — which months are busiest?
-- ────────────────────────────────────────────────────────────
SELECT
    month,
    COUNT(*)                                            AS attendances,
    ROUND(AVG(wait_time_mins), 1)                       AS avg_wait_mins,
    ROUND(100.0 * SUM(four_hr_breach) / COUNT(*), 2)   AS breach_rate_pct
FROM ae_data
GROUP BY month
ORDER BY month;
