# train_bagged_nn.py

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.ensemble import BaggingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import joblib

import torch
import torch.nn as nn
import torch.optim as optim


# ------------------------
# 1. PyTorch NN Definition
# ------------------------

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


# -------------------------
# 3. Hyperparameter search
# -------------------------

def main():
    # 1. Load data
    train = pd.read_csv("../dataset/processed/train_preprocessed.csv")
    y = train["RiskFlag"].values
    X = train.drop(["ProfileID", "RiskFlag"], axis=1).values
    input_dim = X.shape[1]

    print(f"Total samples: {len(y)}, features: {input_dim}")

    # 2. Train/val split for NN hyperparameter tuning
    X_tr, X_val, y_tr, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 3. Hyperparameter grid (trimmed but still meaningful)
    hidden_layer_configs = [
        (64,),
        (128,),
        (64, 32),
        (128, 64),
    ]
    activations = ["relu", "tanh"]
    alphas = [1e-4, 1e-3]
    lrs = [1e-3, 1e-2]
    epochs = 60  # fixed number of epochs

    best_config = None
    best_f1 = -1.0

    print("Starting NN hyperparameter search...")
    for hl in hidden_layer_configs:
        for act in activations:
            for alpha in alphas:
                for lr in lrs:
                    cfg_str = f"hl={hl}, act={act}, alpha={alpha}, lr={lr}"
                    print(f"\nConfig: {cfg_str}")

                    model = TorchNNWrapper(
                        input_dim=input_dim,
                        hidden_layers=hl,
                        activation=act,
                        alpha=alpha,
                        lr=lr,
                        epochs=epochs,
                        batch_size=512,
                        verbose=False,
                    )

                    model.fit(X_tr, y_tr)
                    preds_val = model.predict(X_val)
                    f1 = f1_score(y_val, preds_val)

                    print(f"Validation F1: {f1:.4f}")

                    if f1 > best_f1:
                        best_f1 = f1
                        best_config = {
                            "hidden_layers": hl,
                            "activation": act,
                            "alpha": alpha,
                            "lr": lr,
                            "epochs": epochs,
                            "batch_size": 512,
                        }

    print("\nBest NN config:", best_config)
    print("Best validation F1:", best_f1)

    # 4. Train best NN config on full data (X, y)
    print("\nTraining best NN on full data...")

    base_nn = TorchNNWrapper(
        input_dim=input_dim,
        hidden_layers=best_config["hidden_layers"],
        activation=best_config["activation"],
        alpha=best_config["alpha"],
        lr=best_config["lr"],
        epochs=best_config["epochs"],
        batch_size=best_config["batch_size"],
        verbose=False,
    )

    base_nn.fit(X, y)

    # 5. Bagging around the NN wrapper
    # IMPORTANT: n_jobs=1 because of PyTorch (pickling & GPU issues).
    print("\nTraining bagged NN...")
    bagged_nn = BaggingClassifier(
        estimator=base_nn,
        n_estimators=30,       # 30 NN models, you can increase if you like
        max_samples=0.7,
        bootstrap=True,
        n_jobs=1,
        random_state=42,
    )

    bagged_nn.fit(X, y)

    # 6. Save bagged NN model
    out_path = "../models/bagged_nn.joblib"
    joblib.dump(bagged_nn, out_path)
    print(f"\nSaved bagged NN model to: {out_path}")


if __name__ == "__main__":
    main()
