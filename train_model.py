# train_model.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("dataset_B_05_2020.csv")

# Target column
y = df["status"]

# Features (drop non-features)
X = df.drop(columns=["status", "url"])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Test Accuracy: {accuracy:.4f}")

# Save artifacts
joblib.dump(model, "model.pkl")
joblib.dump(X.columns.tolist(), "features.pkl")
joblib.dump(accuracy, "accuracy.pkl")

print("✅ Model, features, and accuracy saved successfully")
