import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import f1_score, classification_report

# Load processed data
train = pd.read_csv("../dataset/travel-behavior-insights/processed_train.csv")
test = pd.read_csv("../dataset/travel-behavior-insights/processed_test.csv")

target_col = "spend_category"
id_col = "trip_id"

X = train.drop(columns=[target_col])
y = train[target_col]

# Feature splits
numeric_features = ["num_females", "num_males", "mainland_stay_nights", "island_stay_nights"]
categorical_features = [c for c in X.columns if c not in numeric_features + [id_col]]

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("num", StandardScaler(), numeric_features)
])

# Base neural network
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    max_iter=250,
    alpha=1e-4
)

# Bagging
bagged_nn = BaggingClassifier(
    estimator=mlp,
    n_estimators=10,
    max_samples=0.8,
    bootstrap=True,
    n_jobs=-1
)

pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", bagged_nn)
])

# Fit the model
pipe.fit(X, y)

# Save model
joblib.dump(pipe, "../models/model_bagged_nn.pkl")

# Predict test
test_pred = pipe.predict(test)
submission = pd.DataFrame({
    id_col: test[id_col],
    target_col: test_pred
})
submission.to_csv("submission_baggednn.csv", index=False)

print("Saved bagged NN model → model_bagged_nn.pkl")
print("Saved predictions → submission_baggednn.csv")
