import pandas as pd
import joblib
import shap


# Load model once
model = joblib.load(
    "models/churn_model_xgb.pkl"
)

preprocessor = model.named_steps[
    "preprocessor"
]

classifier = model.named_steps[
    "classifier"
]


def explain_customer(customer_df):

    X_transformed = preprocessor.transform(
        customer_df
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    explainer = shap.TreeExplainer(
        classifier
    )

    shap_values = explainer.shap_values(
        X_transformed
    )

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": shap_values[0]
        }
    )

    importance["abs_value"] = (
        importance["shap_value"].abs()
    )

    importance = importance.sort_values(
        by="abs_value",
        ascending=False
    )

    feature_mapping = {
        "cat__Contract_Month-to-month":
            "Month-to-month Contract",

        "cat__InternetService_Fiber optic":
            "Fiber Optic Internet",

        "cat__OnlineSecurity_No":
            "No Online Security",

        "cat__TechSupport_No":
            "No Tech Support",

        "cat__PaymentMethod_Electronic check":
            "Electronic Check Payment",

        "num__MonthlyCharges":
            "Monthly Charges",

        "num__tenure":
            "Tenure",
        "cat__Dependents_No": "No Dependents",
        "cat__PaperlessBilling_No": "No Paperless Billing",
        "cat__MultipleLines_No": "No Multiple Lines",

        "num__TotalCharges":
            "Total Charges"
    }

    importance["feature"] = (
        importance["feature"]
        .replace(feature_mapping)
    )

    return importance.head(10)