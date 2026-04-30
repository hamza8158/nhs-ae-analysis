"""
run_queries.py
Loads ae_data.csv into SQLite and runs all queries from queries.sql
"""

import pandas as pd
import sqlite3
import os

# ── Load data into SQLite ──────────────────────────────────────────────────────
df = pd.read_csv("data/ae_data.csv")
conn = sqlite3.connect(":memory:")  # in-memory database
df.to_sql("ae_data", conn, if_exists="replace", index=False)
print("✅ Data loaded into SQLite —", len(df), "records\n")

# ── Read queries.sql ───────────────────────────────────────────────────────────
with open("sql/queries.sql", "r") as f:
    raw = f.read()

# Split on the section headers (lines starting with --)
# We run each numbered query block separately
queries = {
    "1. Overview Metrics":           "SELECT COUNT(*) AS total_attendances, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(AVG(los_mins),1) AS avg_los_mins, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct, ROUND(100.0*SUM(four_hr_breach)/COUNT(*),2) AS breach_rate_pct, ROUND(100.0*SUM(left_without_seen)/COUNT(*),2) AS lwbs_rate_pct FROM ae_data",
    "2. Performance by Hospital":    "SELECT hospital, region, COUNT(*) AS attendances, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(100.0*SUM(four_hr_breach)/COUNT(*),2) AS breach_rate_pct, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data GROUP BY hospital, region ORDER BY breach_rate_pct DESC",
    "3. Performance by Region":      "SELECT region, COUNT(*) AS attendances, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(100.0*SUM(four_hr_breach)/COUNT(*),2) AS breach_rate_pct, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data GROUP BY region ORDER BY avg_wait_mins DESC",
    "4. Annual Trend":               "SELECT year, COUNT(*) AS attendances, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(100.0*SUM(four_hr_breach)/COUNT(*),2) AS breach_rate_pct FROM ae_data GROUP BY year ORDER BY year",
    "5. Busiest Days":               "SELECT day_of_week, COUNT(*) AS attendances, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins FROM ae_data GROUP BY day_of_week ORDER BY attendances DESC",
    "6. Triage Breakdown":           "SELECT triage_category, COUNT(*) AS patients, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data GROUP BY triage_category ORDER BY triage_category",
    "7. Age Group Analysis":         "SELECT age_group, COUNT(*) AS patients, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data GROUP BY age_group ORDER BY admission_rate_pct DESC",
    "8. Arrival Mode":               "SELECT arrival_mode, COUNT(*) AS patients, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data GROUP BY arrival_mode ORDER BY admission_rate_pct DESC",
    "9. Top Complaints":             "SELECT chief_complaint, COUNT(*) AS patients, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data GROUP BY chief_complaint ORDER BY patients DESC LIMIT 10",
    "10. High Risk Patients":        "SELECT hospital, COUNT(*) AS high_risk_patients, ROUND(100.0*SUM(admitted)/COUNT(*),2) AS admission_rate_pct FROM ae_data WHERE age_group='Elderly' AND arrival_mode='Ambulance' AND triage_category IN (1,2) GROUP BY hospital ORDER BY high_risk_patients DESC",
    "11. Breach by Department":      "SELECT department, COUNT(*) AS attendances, ROUND(100.0*SUM(four_hr_breach)/COUNT(*),2) AS breach_rate_pct FROM ae_data GROUP BY department ORDER BY breach_rate_pct DESC",
    "12. Monthly Seasonality":       "SELECT month, COUNT(*) AS attendances, ROUND(AVG(wait_time_mins),1) AS avg_wait_mins FROM ae_data GROUP BY month ORDER BY month",
}

os.makedirs("outputs", exist_ok=True)

for name, sql in queries.items():
    print(f"── {name} " + "─" * (50 - len(name)))
    result = pd.read_sql_query(sql, conn)
    print(result.to_string(index=False))
    # Save each result as CSV
    safe_name = name.split(".")[0].strip()
    result.to_csv(f"outputs/query_{safe_name}.csv", index=False)
    print()

conn.close()
print("✅ All queries run. Results saved to outputs/")
