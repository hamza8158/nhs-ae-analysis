"""
preprocessing.py
Cleans the A&E dataset and engineers features ready for the ML model.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

def load_and_clean(path="data/ae_data.csv"):
    df = pd.read_csv(path)
    print(f"✅ Loaded {len(df)} records, {df.shape[1]} columns")

    # ── Drop rows with nulls in key columns ───────────────────
    before = len(df)
    df = df.dropna(subset=["age_group", "triage_category", "wait_time_mins"])
    print(f"   Dropped {before - len(df)} rows with nulls")

    # ── Feature engineering ───────────────────────────────────
    # Is the patient elderly?
    df["is_elderly"] = (df["age_group"] == "Elderly").astype(int)

    # Is it a weekend?
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)

    # Is it winter? (Dec, Jan, Feb)
    df["is_winter"] = df["month"].isin([12, 1, 2]).astype(int)

    # High urgency triage (1 or 2)
    df["high_urgency"] = (df["triage_category"] <= 2).astype(int)

    # Arrived by ambulance
    df["by_ambulance"] = (df["arrival_mode"] == "Ambulance").astype(int)

    # Long wait flag (over 2 hours)
    df["long_wait"] = (df["wait_time_mins"] > 120).astype(int)

    # Age buckets
    df["age_band"] = pd.cut(
        df["age"],
        bins=[0, 17, 34, 49, 64, 100],
        labels=["0-17", "18-34", "35-49", "50-64", "65+"]
    )

    # ── Encode categoricals ───────────────────────────────────
    le = LabelEncoder()
    for col in ["department", "arrival_mode", "chief_complaint",
                "hospital_size", "age_group", "age_band", "tenure" if "tenure" in df.columns else "department"]:
        if col in df.columns:
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    print("✅ Feature engineering done")
    print(f"   New columns: is_elderly, is_weekend, is_winter, high_urgency, by_ambulance, long_wait, age_band")
    return df


def get_features_and_target(df):
    """Returns X (features) and y (target: admitted)"""
    feature_cols = [
        "age",
        "triage_category",
        "wait_time_mins",
        "month",
        "is_elderly",
        "is_weekend",
        "is_winter",
        "high_urgency",
        "by_ambulance",
        "long_wait",
        "department_enc",
        "arrival_mode_enc",
        "chief_complaint_enc",
        "hospital_size_enc",
    ]
    # Only keep columns that exist
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols]
    y = df["admitted"]
    print(f"✅ Features: {list(X.columns)}")
    print(f"   Target: admitted | Class balance: {y.mean():.1%} positive")
    return X, y


if __name__ == "__main__":
    df = load_and_clean()
    X, y = get_features_and_target(df)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/ae_data_processed.csv", index=False)
    print("✅ Processed data saved to data/ae_data_processed.csv")
