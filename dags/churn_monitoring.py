"""Airflow DAG that checks how well the model works on the new customers.

The real churn answers arrive later than the predictions. This DAG compares
every predicted batch with its real answers (data/actual_churn/) and saves
one row of scores per batch to data/monitoring/batch_scores.csv.

The file is rewritten from scratch on every run, so running it twice never
creates duplicate rows. Steps: score_batches
"""

import pandas as pd
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

from src import config
from src.data import load_data
from src.predict import score_predictions


def score_batches_step():
    """Score every batch that has predictions, and save all the scores to one CSV file."""
    all_scores = []

    for batch_number in range(1, config.NUMBER_OF_BATCHES + 1):
        predictions_file = config.PREDICTIONS_DIR / f"batch_{batch_number}_predictions.csv"
        if not predictions_file.exists():
            continue  # this batch has not been predicted yet

        predictions_df = pd.read_csv(predictions_file)
        actual_df = load_data(config.ACTUAL_CHURN_DIR / f"batch_{batch_number}.csv")

        scores = {"batch": batch_number}
        scores.update(score_predictions(predictions_df, actual_df))
        all_scores.append(scores)

    if len(all_scores) == 0:
        raise ValueError("No predictions found. Run the churn_prediction DAG first.")

    scores_df = pd.DataFrame(all_scores)
    config.MONITORING_FILE.parent.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(config.MONITORING_FILE, index=False)

    print(scores_df.to_string(index=False))
    print(f"Scores for {len(scores_df)} batches saved to {config.MONITORING_FILE}")


with DAG(
    dag_id="churn_monitoring",
    description="Compare the predictions with the real churn, batch by batch",
    schedule=None,  # manual only
    tags=["churn"],
) as dag:
    score_batches_task = PythonOperator(task_id="score_batches", python_callable=score_batches_step)
