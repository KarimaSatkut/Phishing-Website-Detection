# app.py

import streamlit as st
import pandas as pd
import joblib

# Load trained artifacts
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")
model_accuracy = joblib.load("accuracy.pkl")

# Load dataset for realistic feature filling
df = pd.read_csv("dataset_B_05_2020.csv")
X_mean = df.drop(columns=["status", "url"]).mean()

# Page setup
st.set_page_config(page_title="Phishing Detection System", layout="centered")

st.title("🔐 Phishing Website Detection System")
st.info(f"📊 Model Test Accuracy (Offline Evaluation): {model_accuracy:.2f}")

st.write("Enter website details below:")

# --- USER INPUTS ---
length_url = st.number_input("URL Length", 0, 300, 38)
nb_dots = st.number_input("Number of dots (.) in URL", 0, 10, 1)
nb_at = st.number_input("Number of '@' symbols", 0, 5, 0)
https_token = st.selectbox("HTTPS Present?", [0, 1])
domain_age = st.number_input("Domain Age (in days)", 0, 10000, 2000)

# --- PREDICTION ---
if st.button("Check Website"):
    # Start with realistic mean values
    input_data = X_mean.to_dict()

    # Override with user inputs
    input_data["length_url"] = length_url
    input_data["nb_dots"] = nb_dots
    input_data["nb_at"] = nb_at
    input_data["https_token"] = https_token
    input_data["domain_age"] = domain_age

    # Create DataFrame
    input_df = pd.DataFrame([input_data])[features]

    # Predict class
    prediction = model.predict(input_df)[0]

    # Predict probability
    proba = model.predict_proba(input_df)[0]
    class_index = list(model.classes_).index(prediction)
    probability = proba[class_index]

    # SECURITY-ORIENTED DECISION
    if prediction == 1 or probability < 0.65:
        st.error(
            f"⚠️ Suspicious / Phishing Website\n"
            f"Prediction Probability: {probability:.2f}"
        )
    else:
        st.success(
            f"✅ Legitimate Website\n"
            f"Prediction Probability: {probability:.2f}"
        )
