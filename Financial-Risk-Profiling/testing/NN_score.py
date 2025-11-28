# inference_evaluate_bagged_nn.py
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.base import BaseEstimator, ClassifierMixin

import torch
import torch.nn as nn
import torch.optim as optim


class SimpleNN(nn.Module):
    def __init__(self, input_dim, hidden_layers=(64, 32), activation="relu", alpha=1e-4):
        super().__init__()

        if activation == "relu":
            Act = nn.ReLU
        elif activation == "tanh":
            Act = nn.Tanh
        else:
            Act = nn.Sigmoid

        layers = []
        last_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(last_dim, h))
            layers.append(Act())
            last_dim = h

        layers.append(nn.Linear(last_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)
        self.alpha = alpha  # L2 strength, used outside in loss

    def forward(self, x):
        return self.model(x)


class TorchNNWrapper(BaseEstimator, ClassifierMixin):
    """
    A sklearn-compatible wrapper around SimpleNN
    so that it can be used inside BaggingClassifier.
    """

    def __init__(
        self,
        input_dim=None,
        hidden_layers=(64, 32),
        activation="relu",
        alpha=1e-4,
        lr=1e-3,
        epochs=80,
        batch_size=512,
        device=None,
        verbose=False,
    ):
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.alpha = alpha
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model_ = None  # will be created in fit

    def _to_tensor(self, X, y=None):
        X_np = np.asarray(X, dtype=np.float32)
        X_t = torch.tensor(X_np, dtype=torch.float32).to(self.device)

        if y is None:
            return X_t, None

        y_np = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        y_t = torch.tensor(y_np, dtype=torch.float32).to(self.device)
        return X_t, y_t

    def fit(self, X, y):
        # Lazily infer input_dim if not set
        if self.input_dim is None:
            self.input_dim = X.shape[1]

        # Build a fresh NN
        self.model_ = SimpleNN(
            input_dim=self.input_dim,
            hidden_layers=self.hidden_layers,
            activation=self.activation,
            alpha=self.alpha,
        ).to(self.device)

        X_t, y_t = self._to_tensor(X, y)

        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model_.parameters(), lr=self.lr)

        n_samples = X_t.shape[0]
        batch_size = min(self.batch_size, n_samples)

        for epoch in range(self.epochs):
            # Shuffle indices for mini-batch
            perm = torch.randperm(n_samples)
            X_t = X_t[perm]
            y_t = y_t[perm]

            for i in range(0, n_samples, batch_size):
                xb = X_t[i : i + batch_size]
                yb = y_t[i : i + batch_size]

                optimizer.zero_grad()
                out = self.model_(xb)
                # L2 regularization
                l2_reg = torch.tensor(0.0, device=self.device)
                for p in self.model_.parameters():
                    l2_reg += torch.sum(p**2)

                loss = criterion(out, yb) + self.alpha * l2_reg
                loss.backward()
                optimizer.step()

            if self.verbose and (epoch + 1) % 10 == 0:
                with torch.no_grad():
                    preds = (self.model_(X_t) >= 0.5).float()
                    acc = (preds == y_t).float().mean().item()
                print(f"Epoch {epoch+1}/{self.epochs} - loss={loss.item():.4f} - acc={acc:.4f}")

        # Move model to CPU for safer pickling
        self.model_.to(torch.device("cpu"))
        self.device = torch.device("cpu")

        return self

    def predict(self, X):
        if self.model_ is None:
            raise RuntimeError("You must call fit before predict.")

        # Always run on CPU (model_ is on CPU after fit)
        X_np = np.asarray(X, dtype=np.float32)
        X_t = torch.tensor(X_np, dtype=torch.float32)
        with torch.no_grad():
            probs = self.model_(X_t).cpu().numpy().reshape(-1)
        preds = (probs >= 0.5).astype(int)
        return preds

    def predict_proba(self, X):
        """
        Optional: probability output for compatibility with some metrics.
        Returns array of shape (n_samples, 2) with P(class=0), P(class=1).
        """
        if self.model_ is None:
            raise RuntimeError("You must call fit before predict_proba.")

        X_np = np.asarray(X, dtype=np.float32)
        X_t = torch.tensor(X_np, dtype=torch.float32)
        with torch.no_grad():
            probs1 = self.model_(X_t).cpu().numpy().reshape(-1)
        probs0 = 1.0 - probs1
        return np.vstack([probs0, probs1]).T

    def get_params(self, deep=True):
        # Required for sklearn compatibility
        return {
            "input_dim": self.input_dim,
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "alpha": self.alpha,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "device": self.device,
            "verbose": self.verbose,
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


def main():

    # ------------------------------
    # 1. Load the saved bagged NN model
    # ------------------------------
    model_path = "../models/bagged_nn.joblib"

    print(f"Loading model: {model_path}")
    model = joblib.load(model_path)

    if not hasattr(model, "classes_"):
        model.classes_ = np.array([0, 1], dtype=int)
    if hasattr(model, "estimators_"):
        for est in model.estimators_:
            if not hasattr(est, "classes_"):
                est.classes_ = np.array([0, 1], dtype=int)

    # ------------------------------
    # 2. Load TRAIN preprocessed data
    # ------------------------------
    train = pd.read_csv("../dataset/processed/train_preprocessed.csv")

    y = train["RiskFlag"].values
    X = train.drop(["ProfileID", "RiskFlag"], axis=1).values

    # ------------------------------
    # 3. Predict on TRAIN set
    # ------------------------------
    print("Generating predictions on training data...")
    preds = model.predict(X).astype(int)

    # For ROC-AUC, try to get probabilities if available
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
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

    print("\n========== Bagged Neural Network Training Performance ==========")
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
