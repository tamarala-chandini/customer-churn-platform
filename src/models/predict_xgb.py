import joblib
import pandas as pd

# Load model
model = joblib.load(
    "models/churn_model_xgb.pkl"
)

# Example customer
customer = pd.DataFrame(
    {
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["Fiber optic"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["No"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["Yes"],
        "StreamingMovies": ["Yes"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [89.5],
        "TotalCharges": [1000]
    }
)

prediction = model.predict(customer)

probability = model.predict_proba(customer)

print(
    f"Prediction: {prediction[0]}"
)

print(
    f"Churn Probability: {probability[0][1]:.4f}"
)