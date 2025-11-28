
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.ensemble import BaggingClassifier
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


# -------------------------------
# 2. Sklearn-compatible NN wrapper
# -------------------------------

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
                    l2_reg += torch.sum(p ** 2)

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
    # 1. Load the saved model
    # ------------------------------
    # Change this line depending on which model you want to use:
    model_path = "../models/bagged_nn.joblib"      # or "bagged_nn.joblib"

    print(f"Loading model: {model_path}")
    model = joblib.load(model_path)
    

    # ------------------------------
    # 2. Load test data
    # ------------------------------
    test = pd.read_csv("../dataset/processed/test_preprocessed.csv")

    profile_ids = test["ProfileID"]
    X_test = test.drop(["ProfileID"], axis=1).values

    # ------------------------------
    # 3. Predict using the model
    # ------------------------------
    print("Generating predictions...")
    preds = model.predict(X_test).astype(int)

    # ------------------------------
    # 4. Build output CSV
    # ------------------------------
    out_df = pd.DataFrame({
        "ProfileID": profile_ids,
        "RiskFlag": preds
    })

    out_df.to_csv("../predictions/NN.csv", index=False)
    print("Saved predictions to NN.csv")


if __name__ == "__main__":
    main()
