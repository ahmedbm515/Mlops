"""
pipeline_prefect.py
-------------------
Orchestration du pipeline ML avec Prefect.

Flows disponibles : install, code, train, evaluate, all

Exemples :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = str(PROJECT_DIR / "Churn_Modelling.csv")
MODEL_PATH = str(PROJECT_DIR / "classifier.joblib")

# On ne cible que nos 3 fichiers (sinon les outils scannent aussi venv/, etc.)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd):
    """Exécuter une commande dans le dossier du projet ; échoue si code != 0."""
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)


# --------------------------------------------------------------------------
# TASKS : récupération, dépendances et suivi du code
# --------------------------------------------------------------------------
@task(name="Récupérer le projet (git pull)")
def fetch_project():
    """Étape 06 : met à jour le projet depuis le repo remote (si c'est un repo git)."""
    if (PROJECT_DIR / ".git").exists():
        run_cmd(["git", "pull"])
    else:
        print("Pas de dépôt git ici : récupération ignorée.")


@task(name="Installer les dépendances")
def install_dependencies():
    # accepte requirements.txt ou requirement.txt
    req = "requirements.txt"
    if not (PROJECT_DIR / req).exists() and (PROJECT_DIR / "requirement.txt").exists():
        req = "requirement.txt"
    run_cmd([sys.executable, "-m", "pip", "install", "-r", req])


@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=88", *PROJECT_FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    # -ll : ne remonte que les problèmes de sévérité moyenne ou haute
    run_cmd([sys.executable, "-m", "bandit", "-ll", *PROJECT_FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "tests", "-v"])


# --------------------------------------------------------------------------
# TASKS : étapes ML
# --------------------------------------------------------------------------
@task(name="Préparation des données")
def prepare_data_task():
    return prepare_data(DATA_PATH)


@task(name="Entraînement du modèle")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_model_task(model):
    save_model(model, MODEL_PATH)


@task(name="Chargement du modèle")
def load_model_task():
    return load_model(MODEL_PATH)


@task(name="Évaluation du modèle")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# --------------------------------------------------------------------------
# FLOWS
# --------------------------------------------------------------------------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    """Suivi du code : formatage -> qualité -> sécurité -> tests."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Préparation des données + entraînement (+ sauvegarde du modèle)."""
    x_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle sauvegardé + évaluation."""
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="all")
def all_flow():
    """Pipeline complet : git pull -> install -> code -> données -> modèle."""
    fetch_project()
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias utilisé dans l'énoncé
    "evaluate": evaluate_flow,
    "all": all_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
