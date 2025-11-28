# train_bagged_svm.py

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.ensemble import BaggingClassifier
from sklearn.utils import class_weight
import joblib


def main():
    # 1. Load data
    train = pd.read_csv("../dataset/processed/train_preprocessed.csv")

    y = train["RiskFlag"].values
    X = train.drop(["ProfileID", "RiskFlag"], axis=1).values

    # Optional: quick check on imbalance
    positives = y.sum()
    print(f"Total samples: {len(y)}, positives: {positives} ({positives/len(y):.3f})")

    # 2. Define pipeline: scaling + LinearSVC
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),  # with_mean=False for sparse safety
        ("svc", LinearSVC(max_iter=20000, random_state=42))
    ])

    # 3. Hyperparameter grid for better tuning
    C_values = np.logspace(-3, 3, 13)  # 1e-3 ... 1e3
    param_grid = {
        "svc__C": C_values,
        "svc__class_weight": [None, "balanced"]
    }

    # 4. Stratified CV with F1 scoring
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    print("Running GridSearchCV for Linear SVM...")
    grid.fit(X, y)

    print("\nBest params:", grid.best_params_)
    print("Best CV F1:", grid.best_score_)

    best_svm = grid.best_estimator_

    # 5. Refit best pipeline on the full data (GridSearchCV already did refit=True by default)
    # but we call fit again explicitly for clarity.
    best_svm.fit(X, y)

    # 6. Bagging around the best SVM pipeline
    bagged_svm = BaggingClassifier(
        estimator=best_svm,
        n_estimators=60,
        max_samples=0.7,
        bootstrap=True,
        n_jobs=-1,
        random_state=42
    )

    print("\nTraining bagged SVM on full training data...")
    bagged_svm.fit(X, y)

    # 7. Save bagged model
    out_path = "../models/bagged_svm.joblib"
    joblib.dump(bagged_svm, out_path)
    print(f"\nSaved bagged SVM model to: {out_path}")


if __name__ == "__main__":
    main()
