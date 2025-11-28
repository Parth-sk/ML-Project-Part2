# ============================================================
# Common setup: imports, load preprocessed data, train/val split
# ============================================================
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

RANDOM_STATE = 42

# Load preprocessed train data
train_preprocessed = pd.read_csv("../dataset/processed/train_preprocessed.csv")
print("Preprocessed train shape:", train_preprocessed.shape)

id_col = "ProfileID"
target_col = "RiskFlag"

X = train_preprocessed.drop(columns=[id_col, target_col])
y = train_preprocessed[target_col]

print("X shape:", X.shape)
print("y distribution:")
print(y.value_counts(normalize=True))

# Train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE,
)

print("Train size:", X_train.shape[0])
print("Val size  :", X_val.shape[0])

# ============================================================
# Helper function: evaluate a binary classifier on val set
# ============================================================

def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_val)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_val)
    else:
        y_proba = None

    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_proba) if y_proba is not None else np.nan

    print(f"\n=== {name} Evaluation (Validation Set) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
    }

# ============================================================
# MODEL 1: LOGISTIC REGRESSION
# ============================================================
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

log_reg_base = LogisticRegression(
    solver="liblinear",   # supports l1 and l2
    max_iter=1000,
)

param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "class_weight": [None, "balanced"],
}

grid_log_reg = GridSearchCV(
    estimator=log_reg_base,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=2,   # set to 0 or 1 if too chatty
)

grid_log_reg.fit(X_train, y_train)

print("Best params:", grid_log_reg.best_params_)
print("Best CV ROC-AUC:", grid_log_reg.best_score_)

best_log_reg = grid_log_reg.best_estimator_

log_reg_tuned_metrics = evaluate_model(
    "Logistic Regression (Tuned)",
    best_log_reg,
    X_train,
    y_train,
    X_val,
    y_val,
)

# Retrain on full preprocessed training data
best_log_reg_full = grid_log_reg.best_estimator_
best_log_reg_full.fit(X, y)

joblib.dump(best_log_reg_full, "../models/model_logistic_regression_tuned.pkl")
print("Saved tuned logistic regression model.")
