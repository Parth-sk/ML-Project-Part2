import pandas as pd
import joblib
import os

# ---------------------------
# Load model
# ---------------------------
model_path = "../models/model_logistic_regression_tuned.pkl"
model = joblib.load(model_path)

# ---------------------------
# Load and prepare test data
# ---------------------------
# Example: adjust as needed
test_df = pd.read_csv("../dataset/processed/test_preprocessed.csv")

# The exact feature columns used during training (same order)
feature_cols = [
    col for col in test_df.columns 
    if col not in ["RiskFlag", "ProfileID"]  # remove target if accidentally present
]

X_test = test_df[feature_cols]

# ---------------------------
# Predict probabilities + final predicted class
# ---------------------------
# Logistic regression predicts probabilities via predict_proba
y_proba = model.predict_proba(X_test)[:, 1]

# Use your best tuned threshold
with open("model_logistic_regression_threshold.txt") as f:
    threshold = float(f.read())

y_pred = (y_proba >= threshold).astype(int)

# ---------------------------
# Build output dataframe
# ---------------------------
output = pd.DataFrame({
    "ProfileID": test_df["ProfileID"],
    "RiskFlag": y_pred
})

# ---------------------------
# Save to CSV
# ---------------------------
os.makedirs("../predictions", exist_ok=True)
output_path = "../predictions/logistic_predictions.csv"
output.to_csv(output_path, index=False)

print(f"Saved predictions to: {output_path}")
