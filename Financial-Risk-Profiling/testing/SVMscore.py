import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

def main():

    # ------------------------------
    # 1. Load the saved model
    # ------------------------------
    # Change depending on which model you want to evaluate:
    model_path = "../models/bagged_svm.joblib"     # or "../models/bagged_nn.joblib"

    print(f"Loading model: {model_path}")
    model = joblib.load(model_path)

    # ------------------------------
    # 2. Load TRAIN preprocessed data
    # ------------------------------
    train = pd.read_csv("../dataset/processed/train_preprocessed.csv")

    y = train["RiskFlag"]
    X = train.drop(["ProfileID", "RiskFlag"], axis=1).values

    # ------------------------------
    # 3. Predict on TRAIN set
    # ------------------------------
    print("Generating predictions on training data...")
    preds = model.predict(X).astype(int)

    # For ROC-AUC, need probability estimates or decision function
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        proba = model.decision_function(X)
    else:
        proba = None

    # ------------------------------
    # 4. Compute metrics
    # ------------------------------
    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds)
    rec = recall_score(y, preds)
    f1 = f1_score(y, preds)
    auc = roc_auc_score(y, proba) if proba is not None else float("nan")

    print("\n========== Training Performance ==========")
    print(f"Accuracy:      {acc:.4f}")
    print(f"Precision:     {prec:.4f}")
    print(f"Recall:        {rec:.4f}")
    print(f"F1-score:      {f1:.4f}")
    print(f"ROC-AUC:       {auc:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, preds))

    print("\nClassification Report:")
    print(classification_report(y, preds))


if __name__ == "__main__":
    main()
