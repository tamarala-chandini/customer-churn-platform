import pandas as pd
import joblib

import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)

from xgboost import XGBClassifier



# Load Data


df = pd.read_csv(
    "data/processed/cleaned_telco.csv"
)



# Features & Target


X = df.drop(
    "Churn",
    axis=1
)

y = df["Churn"]



# Column Types


categorical_cols = X.select_dtypes(
    include="object"
).columns

numerical_cols = X.select_dtypes(
    exclude="object"
).columns



# Preprocessing Pipeline


preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_cols
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_cols
        )
    ]
)



# Train/Test Split


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# XGBoost Pipeline


xgb_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="logloss"
            )
        )
    ]
)



# Training


print("Training XGBoost model...")

xgb_model.fit(
    X_train,
    y_train
)



# Prediction


y_pred = xgb_model.predict(
    X_test
)

y_prob = xgb_model.predict_proba(
    X_test
)[:, 1]



# Evaluation


accuracy = accuracy_score(
    y_test,
    y_pred
)

auc = roc_auc_score(
    y_test,
    y_prob
)

report = classification_report(
    y_test,
    y_pred
)

print("\nModel Evaluation")
print("-" * 40)

print(
    f"Accuracy: {accuracy:.4f}"
)

print(
    f"ROC AUC: {auc:.4f}"
)

print("\nClassification Report")

print(report)



# MLflow Tracking


mlflow.set_experiment(
    "customer_churn_prediction"
)

with mlflow.start_run(
    run_name="xgboost_telco_churn"
):

    # Parameters

    mlflow.log_param(
        "model",
        "XGBoost"
    )

    mlflow.log_param(
        "n_estimators",
        300
    )

    mlflow.log_param(
        "max_depth",
        4
    )

    mlflow.log_param(
        "learning_rate",
        0.05
    )

    mlflow.log_param(
        "subsample",
        0.8
    )

    mlflow.log_param(
        "colsample_bytree",
        0.8
    )

    # Metrics

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "roc_auc",
        auc
    )

    # Classification Report

    mlflow.log_text(
        report,
        "classification_report.txt"
    )

    # Model

    mlflow.sklearn.log_model(
        sk_model=xgb_model,
        artifact_path="model"
    )

print(
    "\nMLflow tracking completed."
)



# Save Model


joblib.dump(
    xgb_model,
    "models/churn_model_xgb.pkl"
)

print(
    "\nModel saved successfully!"
)

print(
    "Location: models/churn_model_xgb.pkl"
)