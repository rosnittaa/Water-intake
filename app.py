import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("best_model.pkl")

st.set_page_config(page_title="Hydration Predictor", page_icon="💧")
st.title("💧 Hydration Level Prediction")

# Inputs
age = st.number_input("Age", 1, 100, 25)
weight = st.number_input("Weight (kg)", 20, 150, 60)
water = st.number_input("Daily Water Intake (liters)", 0.0, 10.0, 2.0)

gender = st.selectbox("Gender", ["Female", "Male"])
activity = st.selectbox("Physical Activity Level", ["Low", "Moderate", "High"])
weather = st.selectbox("Weather", ["Hot", "Normal", "Cold"])

# ⚠️ EXACT mappings (must match training)
gender_map = {"Female": 0, "Male": 1}
activity_map = {"Low": 0, "Moderate": 1, "High": 2}
weather_map = {"Hot": 0, "Normal": 1, "Cold": 2}

if st.button("Predict"):

    # 🔥 NUMPY ARRAY IN EXACT ORDER USED DURING TRAINING
    input_array = np.array([[
        age,
        weight,
        water,
        gender_map[gender],
        activity_map[activity],
        weather_map[weather]
    ]])

    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)

    if prediction == 1:
        st.success(f"✅ Good Hydration (Confidence: {probability[0][1]*100:.1f}%)")
    else:
        st.error(f"⚠ Poor Hydration (Confidence: {probability[0][0]*100:.1f}%)")