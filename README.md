# Customer Churn Prediction Platform

## Overview

This project is an end-to-end Machine Learning platform for predicting customer churn in a telecommunications company. The solution combines data preprocessing, machine learning model training, explainable AI, REST API deployment, and an interactive dashboard for real-time predictions.

The goal is to identify customers who are likely to leave the service, enabling proactive retention strategies.

---

## Features

* Data cleaning and preprocessing pipeline
* Exploratory Data Analysis (EDA)
* Baseline Logistic Regression model
* XGBoost model for improved performance
* Model comparison and evaluation
* SHAP-based model explainability
* FastAPI REST API for real-time predictions
* Streamlit dashboard for business users
* Model persistence using Joblib

---

## Project Structure

```text
customer-churn-platform/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── churn_model_xgb.pkl
│   └── logistic_regression.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_model_comparison.ipynb
│   └── 05_shap_explainability.ipynb
│
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   │
│   ├── data/
│   │   └── preprocessing.py
│   │
│   └── models/
│       ├── train.py
│       ├── train_xgb.py
│       ├── predict.py
│       ├── predict_xgb.py
│       └── explain.py
│
├── requirements.txt
└── README.md
```

---

## Dataset

Dataset: Telco Customer Churn Dataset

Target Variable:

* Churn = Yes → Customer left the company
* Churn = No → Customer retained

Key Features:

* Contract Type
* Internet Service
* Monthly Charges
* Total Charges
* Tenure
* Payment Method
* Online Security
* Tech Support
* Multiple Lines

---

## Model Performance

### Logistic Regression

| Metric   | Value |
| -------- | ----- |
| Accuracy | 0.775 |
| ROC-AUC  | 0.819 |

### XGBoost

| Metric   | Value |
| -------- | ----- |
| Accuracy | 0.804 |
| ROC-AUC  | 0.842 |

XGBoost achieved the best overall performance and was selected as the production model.

---

## Explainability

SHAP (SHapley Additive exPlanations) was used to explain model predictions.

Top features influencing churn:

* Month-to-Month Contract
* Tenure
* Monthly Charges
* Fiber Optic Internet
* Online Security
* Tech Support
* Electronic Check Payment

The dashboard displays customer-level explanations showing which features increase or decrease churn risk.

---

## FastAPI Deployment

Start API:

```bash
uvicorn src.api.main:app --reload
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

Example Response:

```json
{
  "prediction": 1,
  "churn_probability": 0.63
}
```

---

## Streamlit Dashboard

Run Dashboard:

```bash
streamlit run dashboard/app.py
```

Dashboard Features:

* Customer data input
* Real-time churn prediction
* Churn probability score
* SHAP explanation table
* User-friendly business interface

---


## Dashboard

### Customer Input Form

![Dashboard Form](docs/images/dashboard_form.png)

### Prediction Results

![Prediction Results](docs/images/dashboard_results.png)

---

## API Documentation

### FastAPI Swagger UI

![API Documentation](docs/images/api_docs.png)

---

## Installation

Clone Repository:

```bash
git clone <repository-url>
cd customer-churn-platform
```

Create Environment:

```bash
python -m venv .venv
```

Activate Environment:

Windows:

```bash
.venv\Scripts\activate
```

Install Dependencies:

```bash
pip install -r requirements.txt
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* SHAP
* FastAPI
* Streamlit
* Joblib
* Jupyter Notebook

---

## Future Improvements

* Docker containerization
* CI/CD pipeline
* Cloud deployment (AWS/Azure/GCP)
* MLflow experiment tracking
* Automated model monitoring
* Batch prediction support

---

