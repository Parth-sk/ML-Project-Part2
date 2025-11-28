import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Paths
MODEL_PATH = "../models/model_logreg.pkl"
TRAIN_PATH = "../dataset/travel-behavior-insights/processed_train.csv"

target_col = "spend_category"
id_col = "trip_id"

# Load data
df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=[target_col])
y = df[target_col]

# Create a test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load saved model (includes its own preprocessing pipeline)
model = joblib.load(MODEL_PATH)

# Evaluate on test split
y_pred = model.predict(X_test)

print("Logistic Regression performance on test split:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Macro F1:", f1_score(y_test, y_pred, average="macro"))
print("\nClassification report:\n")
print(classification_report(y_test, y_pred))
