"""A small hand-made customer table, shared by the tests.

The tests must not depend on the real data files, because those are not on
GitHub (and so not on the CI server).
"""

import pandas as pd


def make_customers():
    """Return 8 cleaned customers: 4 who stayed and 4 who churned."""
    customers_df = pd.DataFrame(
        {
            "customerID": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
            "gender": ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
            "SeniorCitizen": ["No", "No", "Yes", "No", "Yes", "No", "No", "Yes"],
            "Partner": ["Yes", "Yes", "No", "Yes", "No", "No", "No", "No"],
            "Dependents": ["Yes", "No", "No", "Yes", "No", "No", "No", "No"],
            "tenure": [60, 48, 36, 70, 2, 5, 1, 8],
            "PhoneService": ["Yes"] * 8,
            "MultipleLines": ["No", "Yes", "No", "Yes", "No", "Yes", "No", "No"],
            "InternetService": ["DSL", "DSL", "No", "DSL", "Fiber optic", "Fiber optic", "Fiber optic", "Fiber optic"],
            "OnlineSecurity": ["Yes", "Yes", "No internet service", "Yes", "No", "No", "No", "No"],
            "OnlineBackup": ["Yes", "No", "No internet service", "Yes", "No", "No", "No", "Yes"],
            "DeviceProtection": ["Yes", "No", "No internet service", "Yes", "No", "No", "No", "No"],
            "TechSupport": ["Yes", "Yes", "No internet service", "Yes", "No", "No", "No", "No"],
            "StreamingTV": ["No", "Yes", "No internet service", "Yes", "Yes", "No", "Yes", "Yes"],
            "StreamingMovies": ["No", "Yes", "No internet service", "No", "Yes", "No", "Yes", "Yes"],
            "Contract": ["Two year", "One year", "Two year", "Two year",
                         "Month-to-month", "Month-to-month", "Month-to-month", "Month-to-month"],
            "PaperlessBilling": ["No", "Yes", "No", "No", "Yes", "Yes", "Yes", "Yes"],
            "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)", "Mailed check",
                              "Bank transfer (automatic)", "Electronic check", "Electronic check",
                              "Electronic check", "Mailed check"],
            "MonthlyCharges": [55.0, 70.0, 20.0, 80.0, 95.0, 85.0, 75.0, 100.0],
            "TotalCharges": [3300.0, 3360.0, 720.0, 5600.0, 190.0, 425.0, 75.0, 800.0],
            "Churn": ["No", "No", "No", "No", "Yes", "Yes", "Yes", "Yes"],
        }
    )
    return customers_df
