# Our Airflow image: the official Airflow image plus the packages our code needs
FROM apache/airflow:3.3.2-python3.11

COPY requirements-airflow.txt /requirements-airflow.txt

# Installing "apache-airflow==3.3.2" in the same command keeps Airflow at that
# version while pip installs our packages (recommended by the Airflow docs)
RUN pip install --no-cache-dir "apache-airflow==3.3.2" -r /requirements-airflow.txt
