import pandas as pd
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# Load processed data
train = pd.read_csv("../dataset/travel-behavior-insights/processed_train.csv")
test = pd.read_csv("../dataset/travel-behavior-insights/processed_test.csv")

target_col = "spend_category"
id_col = "trip_id"

X = train.drop(columns=[target_col])
y = train[target_col]

# Identify numeric & categorical features
numeric_features = ["num_females", "num_males", "mainland_stay_nights", "island_stay_nights"]
categorical_features = [c for c in X.columns if c not in numeric_features + [id_col]]

# Build pipeline
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("num", StandardScaler(), numeric_features)
])

logreg = LogisticRegression(
    multi_class="multinomial",
    solver="lbfgs",
    max_iter=1000
)

pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", logreg)
])

# Hyperparameter search
params = {
    "model__C": [0.01, 0.1, 1.0, 3.0, 10.0],
    "model__class_weight": [None, "balanced"]
}

grid = GridSearchCV(
    estimator=pipe,
    param_grid=params,
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
    verbose=2
)

grid.fit(X, y)

best_model = grid.best_estimator_
print("Best params:", grid.best_params_)

# Save the model
joblib.dump(best_model, "../models/model_logreg.pkl")

# Predict on test
test_pred = best_model.predict(test)
submission = pd.DataFrame({
    id_col: test[id_col],
    target_col: test_pred
})
submission.to_csv("submission_logreg.csv", index=False)

print("Saved logistic regression model → model_logreg.pkl")
print("Saved predictions → submission_logreg.csv")

#Best params: {'model__C': 1.0, 'model__class_weight': None}