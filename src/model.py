"""
model.py
Trains a Random Forest classifier to predict A&E hospital admissions.
Saves the trained model to models/admission_model.pkl
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#0f1117",
    "axes.edgecolor":   "#333",
    "axes.labelcolor":  "#ccc",
    "xtick.color":      "#999",
    "ytick.color":      "#999",
    "text.color":       "#eee",
    "grid.color":       "#1e2130",
    "font.family":      "monospace",
})
ACCENT  = "#00d4ff"
ACCENT2 = "#ff6b6b"

os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── Load preprocessed data ─────────────────────────────────────────────────────
from preprocessing import load_and_clean, get_features_and_target

df = load_and_clean()
X, y = get_features_and_target(df)

# ── Train / test split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Train: {len(X_train)} | Test: {len(X_test)}")

# ── Model 1: Logistic Regression (baseline) ────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_sc)[:, 1])
print(f"\n── Logistic Regression ──")
print(f"   AUC: {lr_auc:.4f}")
print(classification_report(y_test, lr.predict(X_test_sc)))

# ── Model 2: Random Forest ─────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                             min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
print(f"\n── Random Forest ──")
print(f"   AUC: {rf_auc:.4f}")
print(classification_report(y_test, rf.predict(X_test)))

# Cross-validation
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="roc_auc")
print(f"   5-Fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── Save best model ────────────────────────────────────────────────────────────
with open("models/admission_model.pkl", "wb") as f:
    pickle.dump(rf, f)
print("\n✅ Model saved to models/admission_model.pkl")

# ══════════════════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── Fig 6: ROC Curve ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
for model, X_t, label, color in [
    (lr, X_test_sc, f"Logistic Regression (AUC={lr_auc:.3f})", ACCENT2),
    (rf, X_test,    f"Random Forest (AUC={rf_auc:.3f})",        ACCENT),
]:
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_t)[:, 1])
    ax.plot(fpr, tpr, lw=2, color=color, label=label)
ax.plot([0,1],[0,1], "--", color="#555", lw=1, label="Random baseline")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Admission Prediction", fontsize=13, color="#fff", pad=12)
ax.legend(facecolor="#1a1d27", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/fig6_roc_curve.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved fig6")

# ── Fig 7: Confusion Matrix ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, rf.predict(X_test))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Admitted","Admitted"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix — Random Forest", fontsize=13, color="#fff", pad=12)
plt.tight_layout()
plt.savefig("outputs/fig7_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved fig7")

# ── Fig 8: Feature Importance ─────────────────────────────────────────────────
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(importances.index, importances.values, color=ACCENT, alpha=0.85)
ax.set_xlabel("Feature Importance")
ax.set_title("Feature Importance — Random Forest", fontsize=13, color="#fff", pad=12)
ax.bar_label(bars, labels=[f"{v:.3f}" for v in importances.values],
             padding=4, color="#eee", fontsize=8)
plt.tight_layout()
plt.savefig("outputs/fig8_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved fig8")

print("\n🎉 Model training complete! Check outputs/ for charts.")
