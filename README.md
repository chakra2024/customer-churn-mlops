# Customer Churn Prediction – End-to-End MLOps Pipeline

[![CI](https://github.com/chakra2024/customer-churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/chakra2024/customer-churn-mlops/actions/workflows/ci.yml)

Predicts which telecom customers are likely to leave (churn), and automates the whole machine learning workflow with common MLOps tools: **Airflow** pipelines for training, prediction and monitoring, **MLflow** experiment tracking and model registry, a **FastAPI** prediction service, and **GitHub Actions** CI with tests and linting. Everything runs locally with Docker and free, open-source tools.

---

## Business problem

A telecom company loses revenue every time a customer cancels their contract. Keeping an existing customer (for example with a discount or a better plan) is much cheaper than winning a new one, but the company first needs to know **who is likely to leave**.

This project predicts the churn probability of each customer, so the retention team can contact the risky ones in time.

**Main metric: recall for churners.** A missed churner is a lost customer, while a false alarm only costs a retention offer. The model is therefore tuned to find as many churners as possible, while keeping precision acceptable. Accuracy alone would be misleading: about 26% of customers churn, so a model that predicts "no churn" for everyone is already 74% accurate and completely useless.

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 19 features such as contract type, tenure, services and charges).

---

## Architecture

```mermaid
flowchart LR
    RAW[("Raw CSV<br/>7,043 customers")] --> SPLIT["Data split<br/>src/split_data.py"]
    SPLIT --> HIST[("Historical data<br/>80%")]
    SPLIT --> BATCH[("8 weekly batches<br/>new customers, no Churn")]
    SPLIT --> ACTUAL[("Actual churn<br/>real answers")]

    subgraph AIRFLOW["Airflow (Docker Compose)"]
        TRAIN["churn_training<br/>load → validate → train → evaluate"]
        PRED["churn_prediction<br/>load batch → validate → predict"]
        MON["churn_monitoring<br/>score each batch"]
    end

    HIST --> TRAIN
    TRAIN --> MODEL[("Model<br/>joblib")]
    TRAIN --> MLFLOW["MLflow<br/>runs + model registry"]
    BATCH --> PRED
    MODEL --> PRED
    PRED --> PREDS[("Predictions<br/>per batch")]
    PREDS --> MON
    ACTUAL --> MON
    MON --> SCORES[("Batch scores<br/>recall, precision, F1")]

    MODEL --> API["FastAPI<br/>POST /predict"]
    CLIENT(["Any application"]) --> API
```

**How it works**
1. **Data split:** 80% of the customers are historical data for analysis and training. The other 20% are kept aside and cut into **8 batches** that simulate 8 weeks of new customers. The real churn answers of the batches are stored separately, so the prediction pipeline never sees them.
2. **Training pipeline** (`churn_training`): cleans and validates the historical data, trains the model, evaluates it on a test set, and logs the run to **MLflow** (parameters, metrics, model), where the model is registered as a new version.
3. **Prediction pipeline** (`churn_prediction`): each run takes the **next batch** of new customers, validates it and saves churn predictions, like a weekly job.
4. **Monitoring pipeline** (`churn_monitoring`): when the real outcomes are known, compares the predictions with them batch by batch, to show whether the model still performs well.
5. **API:** a FastAPI service returns the churn probability of one customer on request.

---

## Tech stack

| Tool | Used for |
|---|---|
| Python, pandas, scikit-learn | Data preparation and modeling (Logistic Regression, Random Forest) |
| Jupyter, matplotlib, seaborn | Exploratory data analysis and model comparison |
| Apache Airflow 3 | Training, prediction and monitoring pipelines (DAGs) |
| Docker, Docker Compose | Running Airflow, its Postgres database and MLflow locally |
| MLflow | Experiment tracking and model registry |
| FastAPI, uvicorn | Prediction API |
| pytest | Unit tests |
| ruff | Code style and linting |
| GitHub Actions | CI: runs ruff and pytest on every push and pull request |

---

## Project structure

```
customer-churn-mlops/
├── .github/workflows/ci.yml   # CI: ruff + pytest on every push and pull request
├── api/
│   └── main.py                # FastAPI app: GET /health, POST /predict
├── dags/
│   ├── churn_training.py      # Airflow: load → validate → train → evaluate (+ MLflow)
│   ├── churn_prediction.py    # Airflow: predict the next batch of new customers
│   └── churn_monitoring.py    # Airflow: score every predicted batch against the real churn
├── notebooks/
│   ├── 00_data_split.ipynb    # Historical data / new-customer batches split
│   ├── 01_data_prep_and_eda.ipynb  # Cleaning and exploratory data analysis
│   └── 02_modeling.ipynb      # Model comparison and final model choice
├── src/
│   ├── config.py              # All settings: paths, column names, model settings
│   ├── data.py                # Load, clean and validate the data
│   ├── split_data.py          # Create the historical data and the 8 batches
│   ├── train.py               # Train, evaluate, save and log the model to MLflow
│   └── predict.py             # Predict a batch and score predictions
├── tests/                     # pytest tests on small hand-made data
├── docs/images/               # Screenshots used in this README
├── Dockerfile                 # Airflow image with the project's ML packages
├── docker-compose.yaml        # Airflow (4 containers) + Postgres + MLflow
├── requirements.txt           # Python packages for the laptop and CI
├── requirements-airflow.txt   # Extra packages for the Airflow image
└── pyproject.toml             # ruff and pytest settings
```

Data, models, logs and MLflow files are created locally and are not stored in the repository.

---

## How to run

**Requirements:** Git, Python 3.11, Docker Desktop. About 3 GB of free RAM for Airflow and MLflow.

### 1. Set up the project

```bash
git clone https://github.com/chakra2024/customer-churn-mlops.git
cd customer-churn-mlops

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### 2. Get the data

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and save it in `data/raw/`.

Then create the historical data and the 8 batches of new customers:

```bash
python -m src.split_data
```

Expected: `data/processed/historical.csv`, `data/customer_batches/batch_1.csv` … `batch_8.csv` and `data/actual_churn/batch_1.csv` … `batch_8.csv`.

### 3. Run the tests and the linter

```bash
pytest
ruff check .
```

### 4. Start Airflow and MLflow

```bash
docker compose build            # first time only: builds the Airflow image
docker compose up airflow-init  # first time only: sets up Airflow's database and login
docker compose up -d            # starts Airflow and MLflow in the background
```

| Service | Address | Login |
|---|---|---|
| Airflow | http://localhost:8080 | `airflow` / `airflow` |
| MLflow | http://localhost:5000 | none |

To stop everything: `docker compose down`.

### 5. Run the pipelines in Airflow

In the Airflow UI, open each DAG and click **Trigger**:
1. **`churn_training`**: trains the model, saves it to `models/` and logs the run to MLflow.
2. **`churn_prediction`**: predicts the next batch. Trigger it up to 8 times (batch 1, then 2, … 8). Results: `data/predictions/batch_N_predictions.csv`.
3. **`churn_monitoring`**: scores all predicted batches against the real churn. Results: `data/monitoring/batch_scores.csv`.

To start the predictions again from batch 1, delete the files in `data/predictions/`.

The model can also be trained from the command line (MLflow must be running): `python -m src.train`

### 6. Explore MLflow

At http://localhost:5000, open the **churn-prediction** experiment to compare runs (parameters and metrics side by side), and **Models → churn_model** to see the registered model versions.

### 7. Start the prediction API

```bash
uvicorn api.main:app --reload
```

Open http://localhost:8000/docs, choose **POST /predict** → **Try it out** → **Execute**. An example customer is already filled in. Example response:

```json
{"churn_probability": 0.86, "churn_prediction": "Yes"}
```

The API needs a trained model in `models/` (step 5).

---

## Results

### Model comparison (test set, 1,127 customers, 299 churners)

| Model | Accuracy | Precision | **Recall** | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.816 | 0.697 | 0.545 | 0.612 | 0.848 |
| Random Forest (baseline) | 0.789 | 0.634 | 0.482 | 0.548 | 0.821 |
| **Logistic Regression (tuned)** ✅ | 0.754 | 0.524 | **0.799** | **0.633** | **0.848** |
| Random Forest (tuned) | 0.761 | 0.535 | 0.776 | 0.633 | 0.848 |

**Chosen model: tuned Logistic Regression** (`C=1`, `class_weight="balanced"`).
- It finds the most churners: **239 of 299** (recall 0.80), and is tied for the best F1 and ROC-AUC.
- It is simple and explainable: each feature has a clear direction (a month-to-month contract increases the churn risk, a long tenure decreases it).
- The tuned Random Forest reaches the same F1 and ROC-AUC but is more complex, so it adds nothing.
- Trade-off accepted: more false alarms, because a retention offer costs much less than a lost customer.

**Main churn drivers:** month-to-month contract, short tenure, fiber optic internet, electronic check payment and missing add-on services (online security, tech support).

### Monitoring on new customers

The model keeps a similar recall on the new weekly batches as on the test set (0.80):

| Batch | Customers | Actual churners | Recall | Precision | F1 |
|---|---|---|---|---|---|
| 1 | 177 | 53 | 0.830 | 0.579 | 0.682 |
| 2 | 177 | 44 | 0.773 | 0.447 | 0.567 |
| 3 | 177 | 40 | 0.750 | 0.435 | 0.550 |

### Experiment tracking

MLflow was used to compare regularisation settings: `C=0.01` gave a lower recall (0.786) than `C=1` (0.799), so `C=1` was kept and its registered version was marked with the alias **`champion`**.

---

## Screenshots

**Airflow: the three pipelines**

![Airflow DAGs](docs/images/airflow_dags.png)

**Airflow: training pipeline run**

![Airflow training graph](docs/images/airflow_training_graph.png)

**Airflow: prediction pipeline run**

![Airflow prediction graph](docs/images/airflow_prediction_graph.png)

**MLflow: training runs compared**

![MLflow runs](docs/images/mlflow_runs.png)

**MLflow: model registry**

![MLflow model registry](docs/images/mlflow_model_registry.png)

**MLflow: champion model (version 2) with its metrics and parameters**

![MLflow final model evaluation](docs/images/mlflow_final_model_evaluation.png)

**FastAPI: interactive documentation with a prediction**

![FastAPI docs](docs/images/fastapi_docs.png)

---

## Possible improvements

- Load the model in the API and the prediction pipeline from the MLflow registry (`models:/churn_model@champion`) instead of a file
- Data drift monitoring (compare the new customers' features with the training data)
- A Streamlit dashboard for the retention team, on top of the API
- Run the API in Docker together with the rest of the stack
- Store data and predictions in a database (Postgres) instead of CSV files

