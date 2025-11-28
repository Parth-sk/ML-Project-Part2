import pandas as pd
import joblib
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

# ---------------------------
# Load tuned model
# ---------------------------
model_path = "../models/model_logistic_regression_tuned.pkl"
model = joblib.load(model_path)

# ---------------------------
# Load and prepare TRAIN data
# ---------------------------
train_df = pd.read_csv("../dataset/processed/train_preprocessed.csv")

# Feature columns (same as training)
feature_cols = [
    col for col in train_df.columns 
    if col not in ["RiskFlag", "ProfileID"]
]

X_train = train_df[feature_cols]
y_train = train_df["RiskFlag"]

# ---------------------------
# Predict probabilities
# ---------------------------
y_proba = model.predict_proba(X_train)[:, 1]

# Load tuned threshold
with open("../training/model_logistic_regression_threshold.txt") as f:
    threshold = float(f.read())

y_pred = (y_proba >= threshold).astype(int)

# ---------------------------
# Compute metrics
# ---------------------------
acc = accuracy_score(y_train, y_pred)
prec = precision_score(y_train, y_pred)
rec = recall_score(y_train, y_pred)
f1 = f1_score(y_train, y_pred)
auc = roc_auc_score(y_train, y_proba)

print("\n========== Logistic Regression Training Set Performance ==========")
print(f"Accuracy:      {acc:.4f}")
print(f"Precision:     {prec:.4f}")
print(f"Recall:        {rec:.4f}")
print(f"F1-score:      {f1:.4f}")
print(f"ROC-AUC:       {auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_train, y_pred))

print("\nClassification Report:")
print(classification_report(y_train, y_pred))
