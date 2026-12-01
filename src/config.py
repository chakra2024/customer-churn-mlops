"""Settings for the churn project: file paths, column names and model settings.

All other files import their settings from here, so a value only has to be
changed in one place.
"""

from pathlib import Path

# Project folder (the folder that contains "src")
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Data files
RAW_FILE = PROJECT_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
HISTORICAL_FILE = PROJECT_DIR / "data" / "processed" / "historical.csv"
CLEAN_FILE = PROJECT_DIR / "data" / "processed" / "historical_clean.csv"  # historical data after cleaning
TEST_SET_FILE = PROJECT_DIR / "data" / "processed" / "test_set.csv"  # the 20% test rows, used to evaluate the model
BATCHES_DIR = PROJECT_DIR / "data" / "customer_batches"  # new customers, without Churn
ACTUAL_CHURN_DIR = PROJECT_DIR / "data" / "actual_churn"  # the real answers, used only for monitoring
CURRENT_BATCH_FILE = PROJECT_DIR / "data" / "processed" / "current_batch.csv"  # the batch being predicted, cleaned
PREDICTIONS_DIR = PROJECT_DIR / "data" / "predictions"
MONITORING_FILE = PROJECT_DIR / "data" / "monitoring" / "batch_scores.csv"  # model scores for each predicted batch

# Saved model
MODEL_FILE = PROJECT_DIR / "models" / "churn_model.joblib"
METRICS_FILE = PROJECT_DIR / "models" / "metrics.json"  # the trained model's test scores (accuracy ... ROC-AUC)

# Column names
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Splitting settings
RANDOM_SEED = 42
TEST_SIZE = 0.20
RESERVE_SHARE = 0.20
NUMBER_OF_BATCHES = 8

# Final model settings (tuned Logistic Regression from 02_modeling.ipynb)
MODEL_C = 1
MODEL_CLASS_WEIGHT = "balanced"
