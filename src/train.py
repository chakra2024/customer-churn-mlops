"""Train the churn model, evaluate it, save it and log the run to MLflow.

Run with:
    python -m src.train
"""

import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data import clean_data, load_data, split_features_target, validate_data


def build_pipeline():
    """Create the preprocessing steps and the model as one Pipeline.

    Numeric columns are scaled, and text columns are one-hot encoded.
    The model is the tuned Logistic Regression chosen in 02_modeling.ipynb.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), config.NUMERIC_COLUMNS),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), config.CATEGORICAL_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )

    model = LogisticRegression(
        C=config.MODEL_C,
        class_weight=config.MODEL_CLASS_WEIGHT,
        max_iter=1000,
        random_state=config.RANDOM_SEED,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", model),
        ]
    )
    return pipeline


def train_model(X_train, y_train):
    """Build the pipeline and fit it on the training data."""
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model, X_test, y_test):
    """Return the main scores of the model on the test data, as a dictionary."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]  # probability of churn

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    return metrics


def save_model(model, file_path):
    """Save the trained pipeline to a file with joblib."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, file_path)


def log_to_mlflow(model, metrics, training_rows):
    """Record this training run in MLflow and register the model as a new version.

    Saves the settings (params), the test scores (metrics) and the model itself.
    The MLflow server must be running (docker compose up -d).
    """
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        # The settings used for this run
        mlflow.log_params(
            {
                "model_type": "LogisticRegression",
                "C": config.MODEL_C,
                "class_weight": config.MODEL_CLASS_WEIGHT,
                "test_size": config.TEST_SIZE,
                "random_seed": config.RANDOM_SEED,
                "training_rows": training_rows,
            }
        )

        # The test scores (accuracy, precision, recall, f1, roc_auc)
        mlflow.log_metrics(metrics)

        # The trained pipeline, also registered as a new version of churn_model.
        # "pickle" is Python's standard save format (like joblib), so no extra library is needed.
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="pickle",
            registered_model_name=config.REGISTERED_MODEL_NAME,
        )

    print(f"Run logged to MLflow (run id: {run.info.run_id})")


def main():
    """Load and prepare the data, train the model, print its scores and save it."""
    raw_df = load_data(config.HISTORICAL_FILE)
    df = clean_data(raw_df)
    validate_data(df)
    X, y = split_features_target(df)

    # Stratified split, so train and test keep the same churn share
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_SEED,
    )
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")

    model = train_model(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)
    print("Test scores:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.3f}")

    save_model(model, config.MODEL_FILE)
    print(f"Model saved to {config.MODEL_FILE}")

    log_to_mlflow(model, metrics, training_rows=len(X_train))


if __name__ == "__main__":
    main()
