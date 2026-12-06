from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


def _score():
    from app.batch import score_high_risk

    return score_high_risk()


def _upload(ti):
    from app.batch import upload_to_s3

    summary = ti.xcom_pull(task_ids="score_customers")
    return upload_to_s3(summary["output_path"])


with DAG(
    dag_id="batch_score_dag",
    start_date=datetime(2026, 1, 1),
    schedule="0 2 * * *",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["batch"],
) as dag:
    score = PythonOperator(task_id="score_customers", python_callable=_score)
    upload = PythonOperator(task_id="upload_to_s3", python_callable=_upload)
    score >> upload
