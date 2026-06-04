import pandas as pd
import sys
import os
API_URL = "http://127.0.0.1:8000/predict"

sys.path.append(
    os.path.abspath(".")
)

from src.models.explain import (
    explain_customer
)
import streamlit as st
import requests

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

st.title(
    "📊 Customer Churn Prediction Dashboard"
)

st.markdown(
    "Predict whether a customer will churn."
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

senior = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)

tenure = st.slider(
    "Tenure",
    0,
    72,
    12
)

monthly_charges = st.number_input(
    "Monthly Charges",
    value=70.0
)

total_charges = st.number_input(
    "Total Charges",
    value=1000.0
)

if st.button("Predict"):

    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    response = requests.post(
        API_URL,
        json=payload
    )

    result = response.json()
    customer_df = pd.DataFrame(
        [payload]
    )

    explanations = explain_customer(
        customer_df
    )

    st.subheader("Prediction Result")

    st.write(
        f"Prediction: {result['prediction']}"
    )

    st.write(
        f"Churn Probability: {result['churn_probability']:.2%}"
    )
    st.subheader(
        "Top Factors Influencing Prediction"
    )

    st.dataframe(
        explanations[
            ["feature", "shap_value"]
        ]
    )