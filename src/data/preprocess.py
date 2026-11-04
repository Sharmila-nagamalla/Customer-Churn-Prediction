from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger


logger = get_logger(__name__)


def load_config():

    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_dataset(file_path):

    logger.info("Loading raw dataset")

    df = pd.read_csv(file_path)

    logger.info("Dataset loaded successfully")
    logger.info("Dataset shape: %s", df.shape)

    return df


def clean_dataset(df):

    logger.info("Starting data cleaning")

    df = df.copy()

    required_columns = [
        "customerID",
        "Churn",
        "TotalCharges"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Required column missing: {column}")

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove spaces from text columns
    for column in df.select_dtypes(include=["object","str"]).columns:
        df[column] = df[column].str.strip()

    # Convert TotalCharges into numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Convert target into binary values
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    # Remove rows where target is missing or invalid
    df = df.dropna(subset=["Churn"])

    df["Churn"] = df["Churn"].astype(int)

    # Remove customer ID because it is an identifier
    df = df.drop(columns=["customerID"])

    logger.info("Data cleaning completed")
    logger.info("Cleaned dataset shape: %s", df.shape)

    return df


def split_and_save(df, output_directory, test_size, random_state):

    logger.info("Splitting dataset")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    train_df = X_train.copy()
    train_df["Churn"] = y_train

    test_df = X_test.copy()
    test_df["Churn"] = y_test

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        output_directory / "train.csv",
        index=False
    )

    test_df.to_csv(
        output_directory / "test.csv",
        index=False
    )

    logger.info("Training and testing datasets saved")
    logger.info("Training shape: %s", train_df.shape)
    logger.info("Testing shape: %s", test_df.shape)


def main():

    config = load_config()

    raw_path = config["data"]["raw_path"]

    df = load_dataset(raw_path)

    cleaned_df = clean_dataset(df)

    split_and_save(
        cleaned_df,
        config["data"]["processed_dir"],
        config["data"]["test_size"],
        config["data"]["random_state"]
    )


if __name__ == "__main__":
    main()