import pandas as pd
import joblib


def main():

    # ------------------------------
    # 1. Load the saved model
    # ------------------------------
    # Change this line depending on which model you want to use:
    model_path = "../models/bagged_svm.joblib"      # or "bagged_nn.joblib"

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

    out_df.to_csv("../predictions/SVMpredictions.csv", index=False)
    print("Saved predictions to predictions.csv")


if __name__ == "__main__":
    main()
