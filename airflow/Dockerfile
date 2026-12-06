FROM apache/airflow:2.9.3-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

USER airflow
RUN git config --global --add safe.directory '*'

COPY airflow/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

RUN python -m venv /home/airflow/drift-venv \
    && /home/airflow/drift-venv/bin/pip install --no-cache-dir \
       "evidently==0.4.40" "pandas==2.2.3" "numpy<2" scikit-learn prometheus-client