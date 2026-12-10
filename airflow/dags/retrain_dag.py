from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator


def _snapshot():
    from app.retrain import snapshot

    return snapshot()


def _feedback():
    from app.retrain import apply_feedback

    return apply_feedback()


def _train(dag_run):
    from app.retrain import run_pipeline

    run_pipeline(force=bool((dag_run.conf or {}).get("force", True)))


def _promote(ti, dag_run):
    from app.retrain import evaluate_and_promote

    snap = ti.xcom_pull(task_ids="snapshot")
    return evaluate_and_promote(snap, force_promote=bool((dag_run.conf or {}).get("force_promote", False)))


def _cleanup(ti):
    from app.retrain import cleanup

    snap = ti.xcom_pull(task_ids="snapshot")
    result = ti.xcom_pull(task_ids="evaluate_and_promote") or {}
    cleanup(snap, promoted=bool(result.get("promoted")))


with DAG(
    dag_id="retrain_dag",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["lifecycle"],
) as dag:
    snapshot = PythonOperator(task_id="snapshot", python_callable=_snapshot)
    feedback = PythonOperator(task_id="merge_feedback", python_callable=_feedback)
    train = PythonOperator(task_id="run_dvc_pipeline", python_callable=_train)
    promote = PythonOperator(task_id="evaluate_and_promote", python_callable=_promote)
    cleanup = PythonOperator(task_id="cleanup", python_callable=_cleanup, trigger_rule="all_done")

    snapshot >> feedback >> train >> promote >> cleanup
