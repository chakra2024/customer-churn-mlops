"""Tests for src/predict.py."""

import pandas as pd

from src.data import split_features_target
from src.predict import predict_churn, score_predictions
from src.train import train_model
from tests.sample_data import make_customers


def test_predict_churn_returns_probability_for_each_customer():
    """Prediction must return one row per customer, the expected columns, and probabilities between 0 and 1."""
    customers_df = make_customers()
    X, y = split_features_target(customers_df)
    model = train_model(X, y)

    results_df = predict_churn(model, customers_df)

    # One row per customer, with the expected columns
    assert len(results_df) == len(customers_df)
    assert list(results_df.columns) == ["customerID", "churn_probability", "churn_prediction"]

    # Probabilities must be between 0 and 1
    assert results_df["churn_probability"].between(0, 1).all()


def test_score_predictions_compares_with_real_churn():
    """Of 2 real churners, the model found 1 (recall 0.5), and 1 of its 2 churn flags was right (precision 0.5)."""
    predictions_df = pd.DataFrame(
        {
            "customerID": ["C1", "C2", "C3", "C4"],
            "churn_probability": [0.9, 0.2, 0.7, 0.1],
            "churn_prediction": ["Yes", "No", "Yes", "No"],
        }
    )
    batch_df = pd.DataFrame(
        {
            "customerID": ["C1", "C2", "C3", "C4"],
            "Churn": ["Yes", "Yes", "No", "No"],
        }
    )

    scores = score_predictions(predictions_df, batch_df)

    assert scores["actual_churners"] == 2
    assert scores["recall"] == 0.5
    assert scores["precision"] == 0.5
