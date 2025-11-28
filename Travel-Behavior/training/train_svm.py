# train_svm_linear.py

import pandas as pd
import joblib

from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

# -------------------
# Config
# -------------------
TRAIN_PATH = "../dataset/travel-behavior-insights/processed_train.csv"
MODEL_PATH = "../models/model_svm_linear.pkl"

target_col = "spend_category"
id_col = "trip_id"

# Numeric features (from dataset description)
numeric_features = [
    "num_females",
    "num_males",
    "mainland_stay_nights",
    "island_stay_nights",
]

# -------------------
# Load data
# -------------------
df = pd.read_csv(TRAIN_PATH)
X = df.drop(columns=[target_col])
y = df[target_col]

# -------------------
# Feature splits
# -------------------
categorical_features = [c for c in X.columns if c not in numeric_features + [id_col]]

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# -------------------
# Preprocessing + Model
# -------------------
# ColumnTransformer: OHE for categoricals, pass numeric through
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)

# Standardize features after OHE (sparse-aware)
scaler = StandardScaler(with_mean=False)

svm = LinearSVC(
    max_iter=5000,
    random_state=42
)

pipe = Pipeline([
    ("preprocess", preprocess),
    ("scale", scaler),
    ("model", svm),
])

# -------------------
# Hyperparameter search
# -------------------
param_grid = {
    "model__C": [0.01, 0.1, 1.0, 3.0, 10.0],
    "model__class_weight": [None, "balanced"],
}

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
    verbose=2
)

grid.fit(X, y)

print("Best params:", grid.best_params_)
print("Best CV macro F1:", grid.best_score_)

best_model = grid.best_estimator_

# -------------------
# Save best model
# -------------------
joblib.dump(best_model, MODEL_PATH)
print(f"Saved best Linear SVM model to: {MODEL_PATH}")

#Best params: {'model__C': 0.01, 'model__class_weight': 'balanced'}
#Best CV macro F1: 0.677133751633456