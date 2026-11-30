"""Load, clean and validate the customer data."""

import pandas as pd

from src import config


def load_data(file_path):
    """Read a CSV file into a DataFrame. Stop with a clear message if it is missing."""
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path)
    return df


def clean_data(raw_df):
    """Return a cleaned copy of the data.

    - TotalCharges is stored as text and has blank values for new customers.
      It is converted to a number, and the blanks become 0.
    - SeniorCitizen is stored as 0/1. It is changed to "No"/"Yes" like the
      other yes/no columns.
    """
    clean_df = raw_df.copy()

    clean_df["TotalCharges"] = pd.to_numeric(clean_df["TotalCharges"], errors="coerce")
    clean_df["TotalCharges"] = clean_df["TotalCharges"].fillna(0)

    clean_df["SeniorCitizen"] = clean_df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    return clean_df


def validate_data(df, has_target=True):
    """Check that the cleaned data is ready to use. Raise an error if not.

    has_target=True  for training data, which must contain Churn.
    has_target=False for new customers, who have no Churn yet. The Churn checks are skipped.
    """
    required_columns = [config.ID_COLUMN] + config.NUMERIC_COLUMNS + config.CATEGORICAL_COLUMNS
    if has_target:
        required_columns.append(config.TARGET_COLUMN)

    # Every column the model needs must be present
    missing_columns = []
    for column in required_columns:
        if column not in df.columns:
            missing_columns.append(column)
    if len(missing_columns) > 0:
        raise ValueError(f"Missing columns: {missing_columns}")

    # The target may only contain "Yes" or "No" (only checked when there is a target)
    if has_target:
        churn_values = set(df[config.TARGET_COLUMN].unique())
        if not churn_values.issubset({"Yes", "No"}):
            raise ValueError(f"Churn must be 'Yes' or 'No', found: {churn_values}")

    # There must be no empty values left after cleaning
    missing_count = df[required_columns].isna().sum().sum()
    if missing_count > 0:
        raise ValueError(f"Data has {missing_count} missing values")

    # Each customer must appear only once
    if df[config.ID_COLUMN].duplicated().any():
        raise ValueError("Data has duplicate customer IDs")


def find_next_batch_number(predictions_dir):
    """Return the number of the first batch that has no predictions file yet.

    For example, if batch_1_predictions.csv and batch_2_predictions.csv exist,
    the next batch is 3. When all batches are done, stop with a clear message.
    """
    for batch_number in range(1, config.NUMBER_OF_BATCHES + 1):
        predictions_file = predictions_dir / f"batch_{batch_number}_predictions.csv"
        if not predictions_file.exists():
            return batch_number

    raise ValueError(
        f"All {config.NUMBER_OF_BATCHES} batches already predicted. "
        f"Delete the files in {predictions_dir} to start again."
    )


def split_features_target(df):
    """Split the data into features (X) and target (y: 1 = churned, 0 = stayed)."""
    X = df.drop(columns=[config.ID_COLUMN, config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN].map({"Yes": 1, "No": 0})
    return X, y
