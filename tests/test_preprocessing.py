import pandas as pd

from src.data.preprocess import clean_dataset


def test_clean_dataset():

    sample_data = pd.DataFrame({
        "customerID": ["C001", "C002", "C003"],
        "gender": ["Female", "Male", "Female"],
        "SeniorCitizen": [0, 1, 0],
        "tenure": [12, 24, 36],
        "MonthlyCharges": [50.5, 70.0, 80.5],
        "TotalCharges": ["606", "1680", "2898"],
        "Churn": ["No", "Yes", "No"]
    })

    cleaned_df = clean_dataset(sample_data)

    # Customer ID should be removed
    assert "customerID" not in cleaned_df.columns

    # Target should be binary
    assert set(cleaned_df["Churn"].unique()).issubset({0, 1})

    # TotalCharges should be numeric
    assert pd.api.types.is_numeric_dtype(
        cleaned_df["TotalCharges"]
    )