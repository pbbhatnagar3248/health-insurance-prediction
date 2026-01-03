import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# Load saved objects
# =========================
scaler = joblib.load("scaler.pkl")
le_gender = joblib.load("label_encoder_gender.pkl")
le_diabetic = joblib.load("label_encoder_diabetic.pkl")
le_smoker = joblib.load("label_encoder_smoker.pkl")
model = joblib.load("best_model.pkl")

# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Insurance Claim Predictor",
    layout="centered"
)

st.title("🏥 Health Insurance Claim Prediction")
st.write("Enter customer details to estimate insurance claim amount")

# =========================
# Input form
# =========================
with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=100, value=30)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
        children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)

    with col2:
        bloodpressure = st.number_input("Blood Pressure", min_value=60, max_value=200, value=120)
        gender = st.selectbox("Gender", le_gender.classes_)
        diabetic = st.selectbox("Diabetic", le_diabetic.classes_)
        smoker = st.selectbox("Smoker", le_smoker.classes_)

    submit = st.form_submit_button("Predict Claim Amount")

# =========================
# Prediction logic
# =========================
if submit:
    # Create dataframe in SAME ORDER as training
    input_df = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "bmi": [bmi],
        "bloodpressure": [bloodpressure],
        "diabetic": [diabetic],
        "children": [children],
        "smoker": [smoker]
    })

    # Encode categorical variables
    input_df["gender"] = le_gender.transform(input_df["gender"])
    input_df["diabetic"] = le_diabetic.transform(input_df["diabetic"])
    input_df["smoker"] = le_smoker.transform(input_df["smoker"])

    # Scale numerical columns
    num_cols = ["age", "bmi", "bloodpressure", "children"]
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    # Predict
    prediction = model.predict(input_df)[0]

    st.success(f"💰 Estimated Insurance Claim Amount: **${prediction:,.2f}**")