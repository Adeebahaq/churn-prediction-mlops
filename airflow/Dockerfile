FROM apache/airflow:2.9.3-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

USER airflow
RUN git config --global --add safe.directory '*'

# Packages used by Izma's DAGs (retrain, batch scoring). Edit airflow/requirements.txt as needed.
COPY airflow/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Separate virtualenv for Evidently so it cannot clash with Airflow's pinned dependencies
RUN python -m venv /home/airflow/drift-venv \
    && /home/airflow/drift-venv/bin/pip install --no-cache-dir \
       "evidently==0.4.40" pandas scikit-learn prometheus-client
