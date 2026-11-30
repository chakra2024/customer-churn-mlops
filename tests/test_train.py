"""Tests for src/train.py."""

from src.data import split_features_target
from src.train import evaluate_model, train_model
from tests.sample_data import make_customers


def test_evaluate_model_returns_all_metrics():
    """The model must train without errors, and evaluation must return all 5 scores."""
    X, y = split_features_target(make_customers())

    # A real project trains and tests on different rows. Here we only check
    # that training works and that every score is returned.
    model = train_model(X, y)
    metrics = evaluate_model(model, X, y)

    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
