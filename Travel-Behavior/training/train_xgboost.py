import pandas as pd
import joblib
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, classification_report

# Load data
train = pd.read_csv("../dataset/travel-behavior-insights/processed_train.csv")
test = pd.read_csv("../dataset/travel-behavior-insights/processed_test.csv")

target_col = "spend_category"
id_col = "trip_id"

X = train.drop(columns=[target_col])
y = train[target_col]

# Feature splits
numeric_features = ["num_females", "num_males", "mainland_stay_nights", "island_stay_nights"]
categorical_features = [c for c in X.columns if c not in numeric_features + [id_col]]

# Preprocessing — only OHE (no scaling needed)
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("num", "passthrough", numeric_features)
])

# XGBoost model
xgb = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42
)

pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", xgb)
])

# Hyperparameter search
params = {
    "model__n_estimators": [200, 300, 400],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.05, 0.1, 0.2],
    "model__subsample": [0.7, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.9, 1.0]
}

search = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=params,
    n_iter=15,
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
    verbose=2,
    random_state=42
)

search.fit(X, y)

best_xgb = search.best_estimator_
print("Best XGB params:", search.best_params_)

# Save model
joblib.dump(best_xgb, "../models/model_xgboost.pkl")

# Predict
test_pred = best_xgb.predict(test)
submission = pd.DataFrame({
    id_col: test[id_col],
    target_col: test_pred
})
submission.to_csv("submission_xgboost.csv", index=False)

print("Saved XGBoost model → model_xgboost.pkl")
print("Saved predictions → submission_xgboost.csv")
