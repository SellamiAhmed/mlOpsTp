import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "customer-churn-mlops")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def _get_git_commit() -> str:
    """Retourne le hash court du commit Git courant si disponible."""
    try:
        git_dir = Path(__file__).resolve().parent / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.exists():
            return "unknown"

        head_content = head_file.read_text(encoding="utf-8").strip()
        if head_content.startswith("ref: "):
            ref_path = git_dir / head_content.removeprefix("ref: ").strip()
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()[:7] or "unknown"
            return "unknown"

        return head_content[:7] or "unknown"
    except OSError:
        return "unknown"


def prepare_data(
    data_path: str = "Churn_Modelling.csv",
    test_size: float = 0.2,
    random_state: int = 1,
    scaler_path: str = "scaler.joblib",
):
    """Charge, nettoie, sépare et normalise les données depuis un fichier CSV."""
    data = pd.read_csv(data_path)

    cols_to_drop = [
        col
        for col in ["RowNumber", "CustomerId", "Surname", "Geography"]
        if col in data.columns
    ]
    data = data.drop(columns=cols_to_drop)

    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])

    data = data.dropna()

    X = data.drop(columns=["Exited"])
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, scaler_path)

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(
    x_train,
    y_train,
    n_estimators: int = 100,
    max_depth: int | None = None,
    random_state: int = 1,
    test_size: float = 0.2,
    run_name: str | None = None,
    log_to_mlflow: bool = True,
):
    """Entraîne un RandomForestClassifier et journalise les infos dans MLflow."""
    effective_run_name = run_name or f"rf-n{n_estimators}-d{max_depth}"
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(x_train, y_train)

    if not log_to_mlflow:
        return model, None

    train_rows = int(len(x_train))
    input_example = x_train[:3] if hasattr(x_train, "__getitem__") else None

    with mlflow.start_run(run_name=effective_run_name) as run:
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": int(n_estimators),
                "max_depth": "None" if max_depth is None else int(max_depth),
                "random_state": int(random_state),
                "test_size": float(test_size),
                "train_rows": train_rows,
            }
        )
        mlflow.set_tags(
            {
                "author": "Ahmed Sellami",
                "model_name": "RandomForestClassifier",
                "git_commit": _get_git_commit(),
            }
        )
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=input_example,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        run_id = run.info.run_id

    return model, run_id


def evaluate_model(
    model,
    x_test,
    y_test,
    run_id: str | None = None,
    artifact_dir: str = "artifacts",
):
    """Évalue le modèle, journalise les métriques et un artefact dans le run MLflow."""
    y_pred = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    print(f"Accuracy: {accuracy} | F1: {f1}")

    if run_id is not None:
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cm_path = out_dir / "confusion_matrix.png"

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
        ax.set_title("Confusion Matrix")
        fig.tight_layout()
        fig.savefig(cm_path)
        plt.close(fig)

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(
                {
                    "accuracy": accuracy,
                    "f1_score": f1,
                }
            )
            mlflow.log_artifact(str(cm_path))

    return accuracy


def save_model(model, model_path: str = "model.joblib"):
    """Sauvegarde le modèle entraîné sur disque."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path: str = "model.joblib"):
    """Charge un modèle sauvegardé depuis le disque."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model=None, model_path: str = "model.joblib", scaler=None):
    """Exécute une prédiction à partir d'un modèle (et scaler optionnel) chargé ou sauvegardé."""
    loaded_model = model if model is not None else load_model(model_path)
    data_to_predict = scaler.transform(features) if scaler is not None else features
    return loaded_model.predict(data_to_predict)