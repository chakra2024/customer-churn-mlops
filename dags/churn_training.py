"""Airflow DAG that trains the churn model.

Run it once at the start, and again only when a new model is needed.
Each run is also recorded in MLflow, and the model is registered as a new version.
Steps: load_data -> validate_data -> train_model -> evaluate_model

Each step is a small function that calls our code in src/. The steps pass
data to each other through files (CSV and joblib).
"""

import json

import joblib
import pandas as pd
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG
from sklearn.model_selection import train_test_split

from src import config
from src.data import clean_data, load_data, split_features_target, validate_data
from src.train import evaluate_model, log_to_mlflow, save_model, train_model


def load_data_step():
    """Load the historical customers, clean them and save the clean file."""
    raw_df = load_data(config.HISTORICAL_FILE)
    clean_df = clean_data(raw_df)
    clean_df.to_csv(config.CLEAN_FILE, index=False)
    print(f"Saved {len(clean_df)} clean rows to {config.CLEAN_FILE}")


def validate_data_step():
    """Check the clean file. An error here turns the task red and stops the run."""
    clean_df = pd.read_csv(config.CLEAN_FILE)
    validate_data(clean_df)
    print("Data is valid")


def train_model_step():
    """Split into train and test sets, train the model and save it.

    Returns the number of training rows. Airflow saves it as an XCom,
    so the evaluate step can log it to MLflow.
    """
    clean_df = pd.read_csv(config.CLEAN_FILE)

    # Stratified split, so both sets keep the same churn share
    train_df, test_df = train_test_split(
        clean_df,
        test_size=config.TEST_SIZE,
        stratify=clean_df[config.TARGET_COLUMN],
        random_state=config.RANDOM_SEED,
    )

    X_train, y_train = split_features_target(train_df)
    model = train_model(X_train, y_train)
    save_model(model, config.MODEL_FILE)

    # Save the test rows, so the next step can evaluate on exactly the same data
    test_df.to_csv(config.TEST_SET_FILE, index=False)
    print(f"Trained on {len(train_df)} rows. Model saved to {config.MODEL_FILE}")
    return len(train_df)


def evaluate_model_step(ti):
    """Score the saved model on the test set, save the scores to a JSON file and log the run to MLflow.

    ti (task instance) is given by Airflow. It is used to read the number of
    training rows that the train_model step returned.
    """
    model = joblib.load(config.MODEL_FILE)
    test_df = pd.read_csv(config.TEST_SET_FILE)
    X_test, y_test = split_features_target(test_df)

    metrics = evaluate_model(model, X_test, y_test)
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")

    with open(config.METRICS_FILE, "w") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    training_rows = ti.xcom_pull(task_ids="train_model")
    log_to_mlflow(model, metrics, training_rows)


with DAG(
    dag_id="churn_training",
    description="Train and evaluate the churn model",
    schedule=None,  # no schedule: runs only when triggered by hand
    tags=["churn"],
) as dag:
    load_data_task = PythonOperator(task_id="load_data", python_callable=load_data_step)
    validate_data_task = PythonOperator(task_id="validate_data", python_callable=validate_data_step)
    train_model_task = PythonOperator(task_id="train_model", python_callable=train_model_step)
    evaluate_model_task = PythonOperator(task_id="evaluate_model", python_callable=evaluate_model_step)

    # The order of the steps
    load_data_task >> validate_data_task >> train_model_task >> evaluate_model_task
