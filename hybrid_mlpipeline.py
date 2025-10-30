#!/usr/bin/env python
# coding: utf-8

# Dataset: Breast Cancer Wisconsin (Diagnostic) -- gotten from kaggle
# Algorithms: Logistic Regression, Decision Tree, Hybrid (Stacking)
# Preprocessing: Missing value handling + Scaling + Encoding


#Importing required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
)
from sklearn.impute import SimpleImputer
from sklearn.utils.multiclass import type_of_target


# Loading dataset
df = pd.read_csv("./data.csv")
print("Original dataset shape:", df.shape)

# Drop ID column if it exists (not useful for prediction)
if "id" in df.columns:
    df = df.drop(columns=["id"])


# data cleaning

# Check how many NaNs exist
print("\nMissing values per column before cleaning:\n", df.isna().sum())

# Define target
TARGET_COL = "diagnosis"

# Separate target from features
y = df[TARGET_COL]
X = df.drop(columns=[TARGET_COL])

# Convert target labels: Malignant (M)=1, Benign (B)=0
y = y.map({"M": 1, "B": 0})

# Identify numeric and categorical features
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]


# Preprocessing (with imputation)

# - Numeric: impute missing with mean, then scale
# - Categorical: impute missing with most frequent, then one-hot encode
preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler())
        ]), num_cols),
        
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ]
)


#Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# Define models

lr = LogisticRegression(max_iter=500)
dt = DecisionTreeClassifier(random_state=42)

pipe_lr = Pipeline([("prep", preprocess), ("clf", lr)])
pipe_dt = Pipeline([("prep", preprocess), ("clf", dt)])

# Hybrid model (stacking)
estimators = [
    ("lr", pipe_lr),
    ("dt", pipe_dt)
]
hybrid = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=500),
    stack_method="predict_proba",
    cv=5,
    passthrough=False
)

# Evaluation function

def evaluate_model(model, X_test, y_test):
    """Compute metrics for a model"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    results = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1 Score":  f1_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_proba[:,1])
    }
    return results, y_pred, y_proba


#  Train models
pipe_lr.fit(X_train, y_train)
pipe_dt.fit(X_train, y_train)
hybrid.fit(X_train, y_train)

# Print resutl

results_lr, yhat_lr, proba_lr = evaluate_model(pipe_lr, X_test, y_test)
results_dt, yhat_dt, proba_dt = evaluate_model(pipe_dt, X_test, y_test)
results_hb, yhat_hb, proba_hb = evaluate_model(hybrid, X_test, y_test)


print("\n MODEL PERFORMANCE EVALUATION")
for name, res in {
    "Logistic Regression": results_lr,
    "Decision Tree": results_dt,
    "Hybrid (Stacked)": results_hb
}.items():
    print(f"\n{name}")
    for metric, value in res.items():
        print(f"  {metric:10s}: {value:.4f}")


# Get Confusion Matrices

print("\n=== CONFUSION MATRICES ===")
print("\nLogistic Regression:\n", confusion_matrix(y_test, yhat_lr))
print("\nDecision Tree:\n", confusion_matrix(y_test, yhat_dt))
print("\nHybrid:\n", confusion_matrix(y_test, yhat_hb))


#  Plot Metrics Comparison

metrics = list(results_lr.keys())
models = ["Logistic Regression", "Decision Tree", "Hybrid"]
values = [
    [results_lr[m] for m in metrics],
    [results_dt[m] for m in metrics],
    [results_hb[m] for m in metrics]
]

plt.figure(figsize=(9,5))
x = np.arange(len(metrics))
width = 0.25
for i, vals in enumerate(values):
    plt.bar(x + i*width, vals, width, label=models[i])

plt.xticks(x + width, metrics)
plt.ylabel("Score")
plt.title("Model Performance Comparison (Breast Cancer Dataset)")
plt.legend()
plt.tight_layout()
plt.savefig("breast_cancer_metrics.png", dpi=150)
plt.show()


#plot ROC curve

plt.figure()
RocCurveDisplay.from_predictions(y_test, proba_lr[:,1], name="Logistic Regression")
RocCurveDisplay.from_predictions(y_test, proba_dt[:,1], name="Decision Tree")
RocCurveDisplay.from_predictions(y_test, proba_hb[:,1], name="Hybrid")
plt.title("ROC Curves (Breast Cancer Dataset)")
plt.tight_layout()
plt.savefig("breast_cancer_roc.png", dpi=150)
plt.show()




