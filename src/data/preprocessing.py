import pandas as pd
import numpy as np


def clean_data(df):
    
    # Fix TotalCharges
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    # Remove ID column
    df.drop(
        "customerID",
        axis=1,
        inplace=True
    )

    # Convert target
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df


if __name__ == "__main__":

    df = pd.read_csv(
        "data/raw/telco.csv"
    )

    df = clean_data(df)

    df.to_csv(
        "data/processed/cleaned_telco.csv",
        index=False
    )

    print("Data preprocessing completed")