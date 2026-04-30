"""
NHS A&E Data Generator
Generates a realistic synthetic dataset modelled on NHS England A&E statistics.
Run this first to create the dataset before anything else.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 10000  # number of patient records

# ── Hospitals ──────────────────────────────────────────────────────────────────
hospitals = {
    "Nottingham University Hospitals":  {"region": "East Midlands",  "size": "large"},
    "Sheffield Teaching Hospitals":     {"region": "Yorkshire",      "size": "large"},
    "Leeds General Infirmary":          {"region": "Yorkshire",      "size": "large"},
    "Manchester Royal Infirmary":       {"region": "North West",     "size": "large"},
    "Birmingham Queen Elizabeth":       {"region": "West Midlands",  "size": "large"},
    "Bristol Royal Infirmary":          {"region": "South West",     "size": "medium"},
    "Royal Victoria Infirmary":         {"region": "North East",     "size": "medium"},
    "Leicester Royal Infirmary":        {"region": "East Midlands",  "size": "medium"},
    "Derbyshire Royal Hospital":        {"region": "East Midlands",  "size": "small"},
    "Barnsley Hospital":                {"region": "Yorkshire",      "size": "small"},
}

dept_types = ["Major A&E", "Single Specialty", "Minor Injuries Unit", "Urgent Treatment Centre"]
arrival_modes = ["Walk-in", "Ambulance", "GP Referral", "Transfer"]
chief_complaints = [
    "Chest Pain", "Abdominal Pain", "Head Injury", "Fracture/Trauma",
    "Breathing Difficulty", "Lacerations", "Stroke Symptoms", "Overdose/Poisoning",
    "Mental Health Crisis", "Urinary Tract Infection", "Back Pain", "Fever/Infection",
    "Fall/Elderly", "Allergic Reaction", "Other",
]

# ── Generate Records ───────────────────────────────────────────────────────────
hospital_names = np.random.choice(list(hospitals.keys()), N)
regions  = [hospitals[h]["region"] for h in hospital_names]
sizes    = [hospitals[h]["size"]   for h in hospital_names]

dates = pd.date_range("2021-01-01", "2024-12-31", periods=N)
dates = pd.DatetimeIndex(np.random.permutation(dates))

ages = np.concatenate([
    np.random.randint(0,  18, int(N * 0.15)),
    np.random.randint(18, 65, int(N * 0.55)),
    np.random.randint(65, 100, int(N * 0.30)),
])
np.random.shuffle(ages)
ages = ages[:N]

dept      = np.random.choice(dept_types,     N, p=[0.55, 0.10, 0.20, 0.15])
arrival   = np.random.choice(arrival_modes,  N, p=[0.50, 0.25, 0.15, 0.10])
complaint = np.random.choice(chief_complaints, N)

# Wait time — ambulance & elderly patients skew longer
base_wait = np.random.exponential(scale=90, size=N)
wait_time = np.where(arrival == "Ambulance",   base_wait * 0.7,  base_wait)
wait_time = np.where(ages > 65,                wait_time * 1.3,  wait_time)
wait_time = np.where(dept == "Minor Injuries Unit", wait_time * 0.6, wait_time)
wait_time = np.clip(wait_time, 5, 720).astype(int)  # minutes

# Triage category (1=most urgent, 5=least)
triage = np.where(ages > 65,   np.random.choice([1,2,3], N, p=[0.20,0.45,0.35]),
         np.where(ages < 5,    np.random.choice([1,2,3], N, p=[0.15,0.40,0.45]),
                               np.random.choice([1,2,3,4,5], N, p=[0.05,0.15,0.35,0.30,0.15])))

# Admitted — driven by triage, age, complaint, arrival
admit_prob = (
    0.05
    + np.where(triage == 1, 0.70, 0)
    + np.where(triage == 2, 0.45, 0)
    + np.where(triage == 3, 0.20, 0)
    + np.where(ages > 75,   0.20, 0)
    + np.where(arrival == "Ambulance", 0.15, 0)
    + np.where(np.isin(complaint, ["Chest Pain","Stroke Symptoms","Breathing Difficulty"]), 0.25, 0)
    + np.random.uniform(-0.05, 0.05, N)
)
admit_prob = np.clip(admit_prob, 0, 1)
admitted   = (np.random.rand(N) < admit_prob).astype(int)

# Left without being seen (LWBS) — long waits, minor complaints
lwbs_prob = np.where(wait_time > 240, 0.15, 0.02)
lwbs      = (np.random.rand(N) < lwbs_prob).astype(int)
lwbs      = np.where(admitted == 1, 0, lwbs)  # can't be both

# Length of stay in A&E (minutes)
los = wait_time + np.where(admitted == 1,
                            np.random.randint(60, 360, N),
                            np.random.randint(10, 120, N))

# 4-hour target breach (NHS target: seen & treated within 4 hours)
breach = (los > 240).astype(int)

df = pd.DataFrame({
    "date":           dates.date,
    "day_of_week":    pd.DatetimeIndex(dates).day_name(),
    "month":          pd.DatetimeIndex(dates).month,
    "year":           pd.DatetimeIndex(dates).year,
    "hospital":       hospital_names,
    "region":         regions,
    "hospital_size":  sizes,
    "department":     dept,
    "age":            ages,
    "age_group":      pd.cut(ages, bins=[0,17,64,100], labels=["Child","Adult","Elderly"]),
    "arrival_mode":   arrival,
    "chief_complaint":complaint,
    "triage_category":triage,
    "wait_time_mins": wait_time,
    "los_mins":       los,
    "four_hr_breach": breach,
    "admitted":       admitted,
    "left_without_seen": lwbs,
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/ae_data.csv", index=False)

print("✅ Dataset generated:", df.shape)
print(f"   Admission rate:  {df['admitted'].mean():.1%}")
print(f"   4hr breach rate: {df['four_hr_breach'].mean():.1%}")
print(f"   LWBS rate:       {df['left_without_seen'].mean():.1%}")
print("\nFirst few rows:")
print(df.head())
