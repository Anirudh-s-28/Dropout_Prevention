"""
===========================================================
LEVEL 3 AGENTIC DROPOUT PIPELINE (ELITE)
Early Risk + Explainability + Survival + Intervention AI
===========================================================
Author: Smaranika Dutta
===========================================================
"""

# =========================================================
# IMPORTS
# =========================================================

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import precision_recall_curve

from xgboost import XGBClassifier
from lifelines import CoxPHFitter

import shap
import matplotlib.pyplot as plt
import joblib


# =========================================================
# CONFIG
# =========================================================

DATA_PATH = Path("datasets/OULAD")
MODEL_PATH = Path("models")

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PATH = MODEL_PATH / f"run_{RUN_ID}"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

EARLY_WINDOW = 30

print(f"\n🚀 Starting ELITE pipeline run: {RUN_ID}")


# =========================================================
# LOAD DATA
# =========================================================

print("Loading datasets...")

student_info = pd.read_csv(DATA_PATH / "studentInfo.csv")

student_vle = pd.read_csv(
    DATA_PATH / "studentVle.csv",
    usecols=["id_student", "date", "sum_click"],
    dtype={
        "id_student": "int32",
        "date": "int16",
        "sum_click": "int16"
    }
)

student_assessment = pd.read_csv(DATA_PATH / "studentAssessment.csv")
registration = pd.read_csv(DATA_PATH / "studentRegistration.csv")


# =========================================================
# 🔥 PREVENT DATA LEAKAGE (VERY IMPORTANT)
# =========================================================

if "date" in student_assessment.columns:
    student_assessment = student_assessment[
        student_assessment["date"] <= EARLY_WINDOW
    ]


# =========================================================
# LABELS
# =========================================================

student_info["dropout"] = (
    student_info["final_result"] == "Withdrawn"
).astype(int)

labels = student_info[["id_student", "dropout"]]


# =========================================================
# EARLY WINDOW
# =========================================================

early_vle = student_vle[student_vle["date"] <= EARLY_WINDOW]


# =========================================================
# ENGAGEMENT FEATURES
# =========================================================

engagement = (
    early_vle.groupby("id_student")
    .agg(
        total_clicks=("sum_click", "sum"),
        avg_clicks=("sum_click", "mean"),
        max_clicks=("sum_click", "max"),
        active_days=("date", "nunique")
    )
    .reset_index()
)

engagement["click_variance"] = (
    early_vle.groupby("id_student")["sum_click"]
    .var()
    .fillna(0)
    .values
)


# =========================================================
# MOMENTUM
# =========================================================

early_sorted = early_vle.sort_values(["id_student", "date"])

early_sorted["row"] = early_sorted.groupby("id_student").cumcount()
early_sorted["count"] = early_sorted.groupby("id_student")["sum_click"].transform("count")
early_sorted["half"] = early_sorted["row"] < (early_sorted["count"] / 2)

early_clicks = (
    early_sorted[early_sorted["half"]]
    .groupby("id_student")["sum_click"]
    .sum()
    .rename("early_clicks")
)

late_clicks = (
    early_sorted[~early_sorted["half"]]
    .groupby("id_student")["sum_click"]
    .sum()
    .rename("late_clicks")
)

momentum = pd.concat([early_clicks, late_clicks], axis=1).fillna(0)

momentum["engagement_ratio"] = (
    momentum["late_clicks"] /
    momentum["early_clicks"].replace(0, 1)
)

momentum["engagement_trend"] = (
    momentum["late_clicks"] - momentum["early_clicks"]
)

momentum.reset_index(inplace=True)


# =========================================================
# INACTIVITY
# =========================================================

course_end = student_vle["date"].max()

last_activity = (
    early_vle.groupby("id_student")["date"]
    .max()
    .reset_index()
)

last_activity["days_since_last_activity"] = (
    course_end - last_activity["date"]
)

last_activity.drop(columns=["date"], inplace=True)


# =========================================================
# ASSESSMENTS
# =========================================================

assessment = (
    student_assessment.groupby("id_student")
    .agg(
        avg_score=("score", "mean"),
        min_score=("score", "min"),
        score_std=("score", "std"),
        num_assessments=("score", "count")
    )
    .reset_index()
)

assessment.fillna(0, inplace=True)


# =========================================================
# MERGE
# =========================================================

df = engagement.merge(momentum, on="id_student", how="left")
df = df.merge(last_activity, on="id_student", how="left")
df = df.merge(assessment, on="id_student", how="left")
df = df.merge(labels, on="id_student", how="left")

df.fillna(0, inplace=True)

print("Dataset shape:", df.shape)


# =========================================================
# MODEL
# =========================================================

X = df.drop(columns=["id_student", "dropout"])
y = df["dropout"]
feature_names = X.columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

model = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    eval_metric="logloss",
    n_jobs=-1
)

print("Training model...")
model.fit(X_train, y_train)


# =========================================================
# EVALUATION
# =========================================================

probs = model.predict_proba(X_test)[:, 1]
pred = (probs >= 0.5).astype(int)

roc = roc_auc_score(y_test, probs)

print(classification_report(y_test, pred))
print("ROC:", roc)


# =========================================================
# 🔥 OPTIMAL THRESHOLD
# =========================================================

precision, recall, thresholds = precision_recall_curve(y_test, probs)

f1 = (2 * precision * recall) / (precision + recall + 1e-9)
best_idx = np.argmax(f1)
best_threshold = thresholds[best_idx]

print("\n🔥 Optimal Threshold:", round(best_threshold, 3))
print("Precision:", round(precision[best_idx], 3))
print("Recall:", round(recall[best_idx], 3))


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

importance.to_csv(
    OUTPUT_PATH / "feature_importance.csv",
    index=False
)

print("\nTop Drivers:")
print(importance.head(10))


# =========================================================
# SHAP
# =========================================================

print("Generating SHAP...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(
    shap_values,
    X_test,
    feature_names=feature_names,
    show=False
)

plt.savefig(
    OUTPUT_PATH / "shap_summary.png",
    bbox_inches='tight'
)
plt.close()


# =========================================================
# 🔥 DECISION ENGINE
# =========================================================

all_probs = model.predict_proba(X)[:, 1]
predictions = (all_probs >= best_threshold).astype(int)

df_predictions = df.copy()

df_predictions["dropout_probability"] = all_probs
df_predictions["prediction"] = predictions


def risk_band(p):
    if p < 0.40:
        return "SAFE"
    elif p < 0.65:
        return "MONITOR"
    elif p < 0.80:
        return "HIGH RISK"
    else:
        return "CRITICAL"


df_predictions["risk_band"] = df_predictions[
    "dropout_probability"
].apply(risk_band)

action_map = {
    "SAFE": "No action needed",
    "MONITOR": "Send motivational nudge",
    "HIGH RISK": "Assign academic mentor",
    "CRITICAL": "Immediate advisor outreach"
}

df_predictions["recommended_action"] = df_predictions[
    "risk_band"
].map(action_map)

df_predictions.to_csv(
    OUTPUT_PATH / "student_risk_predictions.csv",
    index=False
)

print("Risk table saved.")


# =========================================================
# ⭐ EXPECTED DROPOUTS
# =========================================================

expected_dropouts = int(all_probs.sum())

print(f"\n🎯 Expected Dropouts ≈ {expected_dropouts}")


# =========================================================
# 🚀 INTERVENTION SIMULATOR (PORTFOLIO GOLD)
# =========================================================

print("\nRunning intervention simulator...")

df_sorted = df_predictions.sort_values(
    "dropout_probability",
    ascending=False
)

top_15 = int(len(df_sorted) * 0.15)

prevented = df_sorted.head(top_15)["dropout"].sum()

print(f"""
If we intervene on TOP 15% highest-risk students:

Students targeted: {top_15}
Estimated dropouts prevented: {int(prevented)}
Retention lift potential: {round(prevented / expected_dropouts * 100, 2)}%
""")

pd.DataFrame([{
    "students_targeted": top_15,
    "dropouts_preventable": int(prevented),
    "expected_dropouts": expected_dropouts
}]).to_csv(
    OUTPUT_PATH / "intervention_simulation.csv",
    index=False
)


# =========================================================
# SURVIVAL MODEL
# =========================================================

print("Training survival model...")

survival = registration.merge(df, on="id_student")

survival["duration"] = (
    survival["date_unregistration"]
    .fillna(course_end)
    .abs()
)

survival["event"] = survival["dropout"]

survival.drop(
    columns=["id_student", "dropout"],
    inplace=True,
    errors="ignore"
)

survival = pd.get_dummies(
    survival,
    drop_first=True
)

survival.replace([np.inf, -np.inf], np.nan, inplace=True)
survival.dropna(inplace=True)

numeric_cols = survival.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

numeric_cols.remove("duration")
numeric_cols.remove("event")

from sklearn.preprocessing import StandardScaler
scaler_survival = StandardScaler()

survival[numeric_cols] = scaler_survival.fit_transform(
    survival[numeric_cols]
)

cph = CoxPHFitter(
    penalizer=0.1
)

cph.fit(
    survival,
    duration_col="duration",
    event_col="event"
)

with open(OUTPUT_PATH / "survival_summary.txt", "w") as f:
    f.write(str(cph.summary))

print("Survival model trained.")
print("Concordance:", cph.concordance_index_)


# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(model, OUTPUT_PATH / "model.joblib")

pd.Series(feature_names).to_csv(
    OUTPUT_PATH / "features.csv",
    index=False
)

print(f"\n✅ ELITE PIPELINE COMPLETE!")
print(f"Artifacts → {OUTPUT_PATH}")
