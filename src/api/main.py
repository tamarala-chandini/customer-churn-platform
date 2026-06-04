import joblib
import pandas as pd

from fastapi import FastAPI

from src.api.schemas import CustomerData


app = FastAPI(
    title="Customer Churn Prediction API"
)


model = joblib.load(
    "models/churn_model_xgb.pkl"
)


@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API"
    }


@app.post("/predict")
def predict(customer: CustomerData):

    customer_df = pd.DataFrame(
        [customer.model_dump()]
    )

    prediction = model.predict(
        customer_df
    )[0]

    probability = model.predict_proba(
        customer_df
    )[0][1]

    return {
        "prediction": int(prediction),
        "churn_probability": float(
            probability
        )
    }