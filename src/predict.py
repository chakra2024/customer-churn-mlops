"""Load the saved model and predict churn for a batch of new customers.

Run with (the number is the batch, 1 to 8):
    python -m src.predict 1
"""

import sys

import joblib
import pandas as pd

from src import config
from src.data import clean_data, load_data


def load_model(file_path):
    """Load the saved pipeline. Stop with a clear message if it does not exist."""
    if not file_path.exists():
        raise FileNotFoundError(f"Model not found: {file_path}. Run 'python -m src.train' first.")

    model = joblib.load(file_path)
    return model


def predict_churn(model, customers_df):
    """Return a table with each customer's churn probability and prediction.

    customers_df must already be cleaned. The pipeline only uses the feature
    columns it was trained on, so extra columns (like customerID) are ignored.
    """
    probabilities = model.predict_proba(customers_df)[:, 1]  # probability of churn
    predictions = model.predict(customers_df)  # 1 = churn, 0 = stay

    results_df = pd.DataFrame()
    results_df[config.ID_COLUMN] = customers_df[config.ID_COLUMN].values
    results_df["churn_probability"] = probabilities.round(3)
    results_df["churn_prediction"] = pd.Series(predictions).map({1: "Yes", 0: "No"})
    return results_df


def main():
    """Predict churn for one batch and save the results to a CSV file."""
    # Batch number from the command line, for example "python -m src.predict 3"
    if len(sys.argv) > 1:
        batch_number = int(sys.argv[1])
    else:
        batch_number = 1

    batch_file = config.BATCHES_DIR / f"batch_{batch_number}.csv"
    customers_df = clean_data(load_data(batch_file))

    model = load_model(config.MODEL_FILE)
    results_df = predict_churn(model, customers_df)

    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = config.PREDICTIONS_DIR / f"batch_{batch_number}_predictions.csv"
    results_df.to_csv(output_file, index=False)

    churn_count = (results_df["churn_prediction"] == "Yes").sum()
    print(f"Batch {batch_number}: {len(results_df)} customers, {churn_count} predicted to churn")
    print(f"Predictions saved to {output_file}")


if __name__ == "__main__":
    main()
