import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

DATA_FILE = "data_for_training.csv"
os.makedirs("static", exist_ok=True)
os.makedirs("models", exist_ok=True)

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError("Dataset not found. Run: python generate_data.py")

df = pd.read_csv(DATA_FILE)
TARGET = "default"
if TARGET not in df.columns:
    raise ValueError("CSV must contain a 'default' target column.")

# Simple outlier treatment using IQR on numeric input columns.
numeric_cols = df.drop(columns=[TARGET]).select_dtypes(include=np.number).columns
for col in numeric_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    if pd.notna(iqr) and iqr > 0:
        df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

# Feature engineering. The same columns are created at prediction time in app.py.
def add_features(data):
    data = data.copy()
    data["savings_ratio"] = data["savings"] / (data["monthly_income"] + 1)
    data["expense_to_income_ratio"] = data["monthly_expense"] / (data["monthly_income"] + 1)
    data["balance_to_income_ratio"] = data["existing_balance"] / (data["monthly_income"] + 1)
    data["income_per_loan"] = data["monthly_income"] / (data["loan_amount"] + 1)
    data["expense_per_loan"] = data["monthly_expense"] / (data["loan_amount"] + 1)
    data["payment_reliability"] = data["payment_history_score"] / (data["late_payments"] + 1)
    data["age_group"] = pd.cut(
        data["age"], bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"]
    ).astype("object")
    return data

X = add_features(X)

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

numeric_transformer = SkPipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = SkPipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, class_weight="balanced", random_state=42,
        n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
        n_jobs=-1
    )
}

results = {}
best_name, best_auc, best_pipeline = None, -1, None

for name, estimator in models.items():
    # IMPORTANT: SMOTE is inside the imblearn pipeline, so it is fitted
    # only on each training fold and never on validation/test data.
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", estimator)
    ])
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_test)
    probabilities = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    metrics["cv_auc_mean"] = float(cv_scores.mean())
    metrics["cv_auc_std"] = float(cv_scores.std())
    results[name] = metrics

    safe_name = name.lower().replace(" ", "_")
    joblib.dump(pipe, f"models/{safe_name}.joblib")

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-default", "Default"],
                yticklabels=["Non-default", "Default"])
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"static/{safe_name}_confusion.png")
    plt.close()

    if metrics["roc_auc"] > best_auc:
        best_auc, best_name, best_pipeline = metrics["roc_auc"], name, pipe

joblib.dump(best_pipeline, "models/best_model.joblib")

with open("metrics.txt", "w", encoding="utf-8") as f:
    f.write(f"Best model: {best_name}\n\n")
    for name, metrics in results.items():
        f.write(name + "\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")
        f.write("\n")

print("Training completed.")
print("Best model:", best_name)
print("Metrics:", results)
