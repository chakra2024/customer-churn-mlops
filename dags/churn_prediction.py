"""Airflow DAG that predicts churn for the next batch of new customers.

Each run takes the next batch (1, then 2, ... up to 8), like a new weekly file.
Steps: load_batch -> validate_batch -> predict

To start again from batch 1, delete the files in data/predictions/.
"""

import pandas as pd
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

from src import config
from src.data import clean_data, find_next_batch_number, load_data, validate_data
from src.predict import load_model, predict_churn


def load_batch_step():
    """Find the next batch, clean it and save it. Return the batch number.

    The returned value is saved by Airflow as an XCom, so the predict step
    can read it and use the right file name.
    """
    batch_number = find_next_batch_number(config.PREDICTIONS_DIR)

    batch_file = config.BATCHES_DIR / f"batch_{batch_number}.csv"
    customers_df = clean_data(load_data(batch_file))

    # current_batch.csv is a temporary hand-off file: the output of this step and the
    # input of the next steps (each task is a separate process, so they cannot share
    # variables). It is overwritten on every run. The real result is the predictions file.
    customers_df.to_csv(config.CURRENT_BATCH_FILE, index=False)

    print(f"Loaded batch {batch_number}: {len(customers_df)} customers")
    return batch_number


def validate_batch_step():
    """Check the batch. New customers have no Churn yet, so has_target=False."""
    customers_df = pd.read_csv(config.CURRENT_BATCH_FILE)
    validate_data(customers_df, has_target=False)
    print("Batch is valid")


def predict_step(ti):
    """Predict churn for the batch and save the results to a CSV file.

    ti (task instance) is given by Airflow. It is used to read the batch
    number that the load_batch step returned.
    """
    batch_number = ti.xcom_pull(task_ids="load_batch")

    customers_df = pd.read_csv(config.CURRENT_BATCH_FILE)
    model = load_model(config.MODEL_FILE)
    results_df = predict_churn(model, customers_df)

    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = config.PREDICTIONS_DIR / f"batch_{batch_number}_predictions.csv"
    results_df.to_csv(output_file, index=False)

    churn_count = (results_df["churn_prediction"] == "Yes").sum()
    print(f"Batch {batch_number}: {len(results_df)} customers, {churn_count} predicted to churn")
    print(f"Predictions saved to {output_file}")


with DAG(
    dag_id="churn_prediction",
    description="Predict churn for the next batch of new customers",
    schedule=None,  # manual only. For weekly runs, add "from datetime import datetime" and use:
    #   schedule="@weekly",  # every Sunday at midnight, or a cron string: "0 6 * * 1" = every Monday at 06:00
    #   start_date=datetime(2026, 12, 1),  # the date the schedule starts from
    max_active_runs=1,  # one run at a time, so two runs never pick the same batch
    tags=["churn"],
) as dag:
    load_batch_task = PythonOperator(task_id="load_batch", python_callable=load_batch_step)
    validate_batch_task = PythonOperator(task_id="validate_batch", python_callable=validate_batch_step)
    predict_task = PythonOperator(task_id="predict", python_callable=predict_step)

    # The order of the steps
    load_batch_task >> validate_batch_task >> predict_task
