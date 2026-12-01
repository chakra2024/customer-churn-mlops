"""A small web API that predicts churn for one customer.

Run with:
    uvicorn api.main:app --reload
Then open http://localhost:8000/docs to try it in the browser.

Endpoints:
    GET  /health   -> is the API running, and is the model loaded?
    POST /predict  -> send one customer, get their churn probability back
"""

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src import config
from src.data import clean_data


class Customer(BaseModel):
    """The data of one customer, in the same format as the CSV files.

    FastAPI checks every request against this list: a missing field or a
    wrong type (for example text for tenure) is refused with a clear error.
    """

    gender: str
    SeniorCitizen: int  # 0 or 1, as in the CSV files
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    # An example customer, shown on the /docs page ("Try it out")
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "gender": "Female",
                    "SeniorCitizen": 1,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": 8,
                    "PhoneService": "Yes",
                    "MultipleLines": "Yes",
                    "InternetService": "Fiber optic",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": "Yes",
                    "StreamingTV": "Yes",
                    "StreamingMovies": "Yes",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Credit card (automatic)",
                    "MonthlyCharges": 100.15,
                    "TotalCharges": 908.55,
                }
            ]
        }
    }


def load_model_if_available():
    """Load the trained model once, when the API starts. Return None if there is no model file yet."""
    if not config.MODEL_FILE.exists():
        return None
    return joblib.load(config.MODEL_FILE)


app = FastAPI(title="Churn Prediction API", description="Predicts if a telecom customer will churn.")
model = load_model_if_available()


@app.get("/health")
def health():
    """Check that the API is running and the model is loaded."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(customer: Customer):
    """Return the churn probability (0 to 1) and the prediction (Yes/No) for one customer."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not found. Run 'python -m src.train' first.")

    # One customer -> a table with one row, cleaned the same way as the training data
    customer_df = pd.DataFrame([customer.model_dump()])
    customer_df = clean_data(customer_df)

    probability = model.predict_proba(customer_df)[0, 1]  # probability of churn

    if probability >= 0.5:
        prediction = "Yes"
    else:
        prediction = "No"

    return {"churn_probability": round(float(probability), 3), "churn_prediction": prediction}
