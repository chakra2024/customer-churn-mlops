"""Tests for src/predict.py."""

from src.data import split_features_target
from src.predict import predict_churn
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
