import argparse
import os
import subprocess  # nosec B404
import sys
from pathlib import Path
from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

TARGET_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]
PROJECT_DIR = Path(__file__).resolve().parent


def _run_cmd(cmd: list[str], cwd: Path = PROJECT_DIR) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)  # nosec B603
    return res.stdout.strip()


@task(name="Sync Git Repository")
def sync_repo_task(repo_url: str | None = None, branch: str = "main"):
    """Récupère ou met à jour le dépôt Git distant sur la machine."""
    url = repo_url or os.getenv("GIT_REPO_URL")
    if (PROJECT_DIR / ".git").exists():
        _run_cmd(["git", "fetch", "origin", branch])
        _run_cmd(["git", "pull", "--ff-only", "origin", branch])
        return "Repository updated."
    if url:
        parent = PROJECT_DIR.parent
        _run_cmd(["git", "clone", "-b", branch, url, str(PROJECT_DIR)], cwd=parent)
        return "Repository cloned."
    return "No remote URL configured; skipped remote sync."


@task(name="Install Dependencies")
def install_deps_task(requirements_file: str = "requirements.txt"):
    """Installe les dépendances depuis requirements.txt."""
    _run_cmd([sys.executable, "-m", "pip", "install", "-r", requirements_file])
    return "Dependencies installed."


@task(name="Format Code (black)")
def format_code_task():
    """Formate uniquement les fichiers clés du projet avec black."""
    _run_cmd([sys.executable, "-m", "black", "--line-length=100", *TARGET_FILES])
    return "Code formatted."


@task(name="Code Quality (flake8)")
def lint_code_task():
    """Vérifie la qualité syntaxique et PEP8 sur les fichiers clés."""
    _run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *TARGET_FILES])
    return "Code quality passed."


@task(name="Security Scan (bandit)")
def security_scan_task():
    """Analyse la sécurité du code sur les fichiers clés."""
    _run_cmd([sys.executable, "-m", "bandit", "-q", *TARGET_FILES])
    return "Security scan passed."


@task(name="Run Unit Tests (pytest)")
def run_unit_tests_task():
    """Exécute les tests unitaires avec pytest."""
    _run_cmd([sys.executable, "-m", "pytest", "-v"])
    return "Unit tests passed."


@task(name="Prepare Data")
def prepare_data_task(data_path: str = "Churn_Modelling.csv"):
    """Prépare les jeux train/test et sauvegarde scaler.joblib."""
    return prepare_data(data_path)


@task(name="Train Model")
def train_model_task(
    x_train,
    y_train,
    n_estimators: int = 100,
    max_depth: int | None = None,
    run_name: str | None = None,
    log_to_mlflow: bool = True,
):
    """Entraîne le modèle RandomForest et retourne (model, run_id)."""
    return train_model(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        run_name=run_name,
        log_to_mlflow=log_to_mlflow,
    )


@task(name="Save Model")
def save_model_task(model, model_path: str = "model.joblib"):
    """Sauvegarde le modèle sur disque."""
    save_model(model, model_path)
    return model_path


@task(name="Load Model")
def load_model_task(model_path: str = "model.joblib"):
    """Charge un modèle sauvegardé."""
    return load_model(model_path)


@task(name="Evaluate Model")
def evaluate_model_task(model, x_test, y_test, run_id: str | None = None):
    """Évalue le modèle et journalise les métriques/artefacts sur le run MLflow."""
    return evaluate_model(model, x_test, y_test, run_id=run_id)


@task(name="Predict")
def predict_task(features, model_path: str = "model.joblib"):
    """Produit des prédictions à partir du modèle sauvegardé."""
    preds = predict(features, model_path=model_path)
    return preds.tolist() if hasattr(preds, "tolist") else preds


@task(name="Start FastAPI Server")
def start_api_task(host: str = "127.0.0.1", port: int = 8000):
    """Lance le serveur FastAPI avec Uvicorn."""
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="Start MLflow Server")
def start_mlflow_task(
    backend_store_uri: str = "sqlite:///mlflow.db",
    host: str = "127.0.0.1",
    port: int = 5000,
):
    """Lance le serveur MLflow avec backend SQLite."""
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "mlflow",
            "server",
            "--backend-store-uri",
            backend_store_uri,
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="Clean Artifacts")
def clean_artifacts_task():
    """Supprime les artefacts temporaires générés."""
    removed = []
    for fname in ["model.joblib", "scaler.joblib"]:
        fpath = PROJECT_DIR / fname
        if fpath.exists():
            fpath.unlink()
            removed.append(fname)
    return removed


@flow(name="code")
def code_flow(sync_git: bool = False):
    """Vérification du code : formatage, qualité, sécurité et tests unitaires."""
    if sync_git:
        sync_repo_task()
    format_code_task()
    lint_code_task()
    security_scan_task()
    return run_unit_tests_task()


@flow(name="install")
def install_flow(sync_git: bool = False):
    """Installation des dépendances."""
    if sync_git:
        sync_repo_task()
    return install_deps_task()


@flow(name="clean")
def clean_flow():
    """Nettoyage ponctuel des artefacts."""
    return clean_artifacts_task()


@flow(name="mlflow")
def mlflow_flow(sync_git: bool = False):
    """Lance le serveur MLflow."""
    if sync_git:
        sync_repo_task()
    start_mlflow_task()


@flow(name="train")
def train_flow(
    data_path: str = "Churn_Modelling.csv",
    n_estimators: int = 100,
    max_depth: int | None = None,
    run_name: str | None = None,
    sync_git: bool = False,
):
    """Préparation, entraînement (avec tracking MLflow), sauvegarde et évaluation."""
    if sync_git:
        sync_repo_task()
    x_train, x_test, y_train, y_test = prepare_data_task(data_path)
    model, run_id = train_model_task(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        run_name=run_name,
    )
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test, run_id=run_id)
    return run_id


@flow(name="evaluate")
def evaluate_flow(data_path: str = "Churn_Modelling.csv", sync_git: bool = False):
    """Chargement du modèle et évaluation sur le jeu de test."""
    if sync_git:
        sync_repo_task()
    _, x_test, _, y_test = prepare_data_task(data_path)
    model = load_model_task()
    return evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow(data_path: str = "Churn_Modelling.csv", sync_git: bool = False):
    """Exécution régulière des prédictions sur les données disponibles."""
    if sync_git:
        sync_repo_task()
    _, x_test, _, _ = prepare_data_task(data_path)
    return predict_task(x_test)


@flow(name="api")
def api_flow(sync_git: bool = False):
    """Lance le service REST FastAPI via Uvicorn."""
    if sync_git:
        sync_repo_task()
    start_api_task()


@flow(name="all")
def all_flow(
    data_path: str = "Churn_Modelling.csv",
    n_estimators: int = 100,
    max_depth: int | None = None,
    run_name: str | None = None,
    sync_git: bool = True,
):
    """Pipeline complet : sync Git, contrôle code, préparation, entraînement,
    sauvegarde et évaluation."""
    if sync_git:
        sync_repo_task()
    format_code_task()
    lint_code_task()
    security_scan_task()
    run_unit_tests_task()

    x_train, x_test, y_train, y_test = prepare_data_task(data_path)
    model, run_id = train_model_task(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        run_name=run_name,
    )
    save_model_task(model)
    loaded = load_model_task()
    return evaluate_model_task(loaded, x_test, y_test, run_id=run_id)


FLOW_MAP = {
    "all": all_flow,
    "train": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "install": install_flow,
    "clean": clean_flow,
    "code": code_flow,
    "api": api_flow,
    "mlflow": mlflow_flow,
}


def main():
    parser = argparse.ArgumentParser(description="Prefect MLOps Pipeline")
    parser.add_argument(
        "--flow",
        choices=list(FLOW_MAP.keys()),
        default="all",
        help="Flow à exécuter",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Nombre d'arbres pour RandomForestClassifier",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Profondeur maximale des arbres (optionnel)",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Nom explicite du run MLflow",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Désactive la synchronisation Git au démarrage",
    )
    args = parser.parse_args()

    if args.flow in {"train", "all"}:
        FLOW_MAP[args.flow](
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            run_name=args.run_name,
            sync_git=not args.no_sync,
        )
    else:
        FLOW_MAP[args.flow](sync_git=not args.no_sync)


if __name__ == "__main__":
    main()
