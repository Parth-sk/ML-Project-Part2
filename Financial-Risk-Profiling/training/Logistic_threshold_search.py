import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

best_log_reg = joblib.load("../models/model_logistic_regression_tuned.pkl")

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
    random_state=42,
)

best_log_reg.fit(X_train, y_train)

y_val_proba = best_log_reg.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.05, 1.00, 0.01)
best_thr = 0.5
best_f1 = 0.0

for thr in thresholds:
    preds = (y_val_proba >= thr).astype(int)
    f1 = f1_score(y_val, preds)
    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr

print("Best threshold:", best_thr)
print("Best F1:", best_f1)

y_val_pred_tuned = (y_val_proba >= best_thr).astype(int)

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_val_pred_tuned))

print("\nClassification Report:")
print(classification_report(y_val, y_val_pred_tuned))

print("ROC-AUC:", roc_auc_score(y_val, y_val_proba))

import joblib
joblib.dump(best_log_reg, "model_logistic_regression_tuned.pkl")

with open("model_logistic_regression_threshold.txt", "w") as f:
    f.write(str(best_thr))
