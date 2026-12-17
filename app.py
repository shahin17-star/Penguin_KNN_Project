
import streamlit as st
import joblib
import pandas as pd

# Load Model and Scaler
knn = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("🐧 Penguin Species Prediction")

st.write("Enter Penguin Details")

# User Inputs
bill_length = st.number_input(
    "Bill Length (mm)", 30.0, 60.0, 45.0
)

bill_depth = st.number_input(
    "Bill Depth (mm)", 13.0, 22.0, 17.0
)

flipper_length = st.number_input(
    "Flipper Length (mm)", 170.0, 240.0, 200.0
)

body_mass = st.number_input(
    "Body Mass (g)", 2500.0, 6500.0, 4000.0
)

# Prediction
if st.button("Predict Species"):

    input_data = pd.DataFrame([[
        bill_length,
        bill_depth,
        flipper_length,
        body_mass
    ]], columns=[
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g"
    ])

    scaled_data = scaler.transform(input_data)

    prediction = knn.predict(scaled_data)

    st.success(
        f"Predicted Species: {prediction[0]}"
    )
