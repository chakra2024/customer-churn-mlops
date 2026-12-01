"""Tests for api/main.py, using FastAPI's TestClient (no real server needed)."""

from fastapi.testclient import TestClient

from api import main
from src.data import split_features_target
from src.train import train_model
from tests.sample_data import make_customers

client = TestClient(main.app)


def test_health_returns_ok():
    """GET /health must answer with status "ok"."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_churn_probability():
    """POST /predict with one customer must return a probability between 0 and 1 and a Yes/No prediction."""
    # The real model file is not on GitHub, so train a small model on the sample customers
    X, y = split_features_target(make_customers())
    main.model = train_model(X, y)

    # One customer in the API format (SeniorCitizen as 0/1, no customerID, no Churn)
    customer = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 190.0,
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    result = response.json()
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_prediction"] in ["Yes", "No"]
