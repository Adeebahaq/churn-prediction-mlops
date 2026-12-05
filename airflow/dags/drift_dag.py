"""B6: run Evidently drift check daily; if drift is detected, trigger Izma's retrain DAG."""
import json
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

PROJECT = "/opt/airflow/project"
SUMMARY = Path(PROJECT) / "reports/drift/drift_summary.json"
RETRAIN_DAG_ID = "retrain_dag"  # must match dag_id in airflow/dags/retrain_dag.py (Izma)


def drift_detected():
    return json.loads(SUMMARY.read_text())["dataset_drift"]


with DAG(
    dag_id="drift_dag",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["monitoring"],
) as dag:
    run_drift = BashOperator(
        task_id="run_drift_report",
        bash_command=(
            f"cd {PROJECT} && /home/airflow/drift-venv/bin/python "
            "monitoring/drift/drift_report.py {{ '--simulate' if dag_run.conf.get('simulate') else '' }}"
        ),
    )
    check = ShortCircuitOperator(task_id="drift_detected", python_callable=drift_detected)
    trigger = TriggerDagRunOperator(task_id="trigger_retrain", trigger_dag_id=RETRAIN_DAG_ID)

    run_drift >> check >> trigger
