"""Suivi mensuel et reentrainement automatique du modele de prix immobilier.

Chaque execution traite un mois :
  1. collecter  : rejoue les ventes du mois vers l'API (production simulee)
  2. surveiller : mesure l'erreur reelle et la derive (Evidently)
  3. decider    : alerte -> reentrainement, sinon rien
  4. reentrainer: entraine un candidat sur les 24 mois precedents, l'enregistre dans MLflow
  5. promouvoir : le candidat remplace le champion seulement s'il fait mieux sur le mois ecoule
  6. notifier   : compte rendu (et e-mail en cas d'alerte)
Declenchement : bouton "Trigger DAG" puis champ "month" (ex. 2024-03). En production, le DAG serait programme
chaque mois (schedule="@monthly") ; ici on rejoue le calendrier 2024-2025 a la main.
"""
import json
from datetime import datetime

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator

PY = "/home/airflow/ml/bin/python"
PROJET = "/opt/airflow/projet"
MOIS = "{{ params.month }}"
ENV = {"MLFLOW_TRACKING_URI": "http://mlflow:5000", "API_URL": "http://api:8000", "PYTHONWARNINGS": "ignore", "TRAIN_N_JOBS": "1", "GIT_PYTHON_REFRESH": "quiet"}


def commande(script_et_options):
    return f"cd {PROJET} && {PY} src/{script_et_options}"


def decider():
    with open(f"{PROJET}/reports/monitoring/status.json", encoding="utf-8") as f:
        statut = json.load(f)
    return "reentrainer" if statut["reentrainement_necessaire"] else "aucune_action"


with DAG(
    dag_id="retrain_immo",
    description="Suivi du modele immobilier et reentrainement automatique",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    params={"month": Param("2024-01", type="string", pattern=r"^20[0-9]{2}-(0[1-9]|1[0-2])$", description="Mois a traiter (AAAA-MM)")},
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "immobilier"],
) as dag:
    collecter = BashOperator(task_id="collecter", bash_command=commande(f"simulate.py --month {MOIS}"), env=ENV, append_env=True)
    surveiller = BashOperator(task_id="surveiller", bash_command=commande(f"monitor.py --month {MOIS}"), env=ENV, append_env=True)
    choix = BranchPythonOperator(task_id="decider", python_callable=decider)
    reentrainer = BashOperator(task_id="reentrainer", bash_command=commande(f"train.py --before-month {MOIS} --months 24"), env=ENV, append_env=True)
    promouvoir = BashOperator(task_id="promouvoir", bash_command=commande(f"registry.py promote --month {MOIS}"), env=ENV, append_env=True)
    aucune_action = EmptyOperator(task_id="aucune_action")
    notifier = BashOperator(task_id="notifier", bash_command=commande(f"notify.py --month {MOIS}"), env=ENV, append_env=True,
                            trigger_rule="none_failed_min_one_success")

    collecter >> surveiller >> choix >> [reentrainer, aucune_action]
    reentrainer >> promouvoir >> notifier
    aucune_action >> notifier
