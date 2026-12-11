import joblib
import numpy as np
import pandas as pd
import pytest

import model_pipeline
from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


class _DummyRun:
    def __init__(self, run_id: str = "test-run-id"):
        self.info = type("Info", (), {"run_id": run_id})()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _sample_churn_df(rows: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "RowNumber": np.arange(1, rows + 1),
            "CustomerId": np.arange(1000, 1000 + rows),
            "Surname": [f"User{i}" for i in range(rows)],
            "CreditScore": np.linspace(500, 800, rows),
            "Geography": ["France" if i % 2 == 0 else "Spain" for i in range(rows)],
            "Gender": ["Male" if i % 2 == 0 else "Female" for i in range(rows)],
            "Age": np.linspace(22, 60, rows),
            "Tenure": np.arange(rows) % 10,
            "Balance": np.linspace(0, 120000, rows),
            "NumOfProducts": (np.arange(rows) % 3) + 1,
            "HasCrCard": np.arange(rows) % 2,
            "IsActiveMember": (np.arange(rows) + 1) % 2,
            "EstimatedSalary": np.linspace(20000, 150000, rows),
            "Exited": np.arange(rows) % 2,
        }
    )


def test_prepare_data_normal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv_path = tmp_path / "churn.csv"
    _sample_churn_df(20).to_csv(csv_path, index=False)

    x_train, x_test, y_train, y_test = prepare_data(
        str(csv_path),
        scaler_path=str(tmp_path / "scaler.joblib"),
    )
    assert x_train.shape[0] == 16
    assert x_test.shape[0] == 4
    assert len(y_train) == 16 and len(y_test) == 4
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_edge_missing_file():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_train_model_normal():
    X = np.array([[0.1, 1.2], [0.2, 1.1], [2.5, 3.1], [2.8, 2.9], [0.3, 1.0], [2.6, 3.0]])
    y = np.array([0, 0, 1, 1, 0, 1])
    model, run_id = train_model(X, y, log_to_mlflow=False)
    preds = model.predict(X)
    assert run_id is None
    assert len(preds) == len(y)


def test_train_model_edge_empty_data():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 2)), np.array([]), log_to_mlflow=False)


def test_evaluate_model_normal():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0, 1])
    model, _ = train_model(np.vstack([X, X]), np.concatenate([y, y]), log_to_mlflow=False)
    acc = evaluate_model(model, X, y)
    assert 0.0 <= acc <= 1.0


def test_evaluate_model_with_mlflow_run_id(tmp_path, monkeypatch):
    logged_metrics = {}
    logged_artifacts = []

    monkeypatch.setattr(model_pipeline.mlflow, "start_run", lambda run_id=None: _DummyRun(run_id))
    monkeypatch.setattr(
        model_pipeline.mlflow,
        "log_metrics",
        lambda metrics: logged_metrics.update(metrics),
    )
    monkeypatch.setattr(
        model_pipeline.mlflow,
        "log_artifact",
        lambda path: logged_artifacts.append(path),
    )

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0, 1])
    model, _ = train_model(np.vstack([X, X]), np.concatenate([y, y]), log_to_mlflow=False)
    acc = evaluate_model(model, X, y, run_id="run-123", artifact_dir=str(tmp_path / "artifacts"))

    assert 0.0 <= acc <= 1.0
    assert "accuracy" in logged_metrics and "f1_score" in logged_metrics
    assert len(logged_artifacts) == 1


def test_evaluate_model_edge_mismatched_lengths():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0, 1])
    model, _ = train_model(np.vstack([X, X]), np.concatenate([y, y]), log_to_mlflow=False)
    with pytest.raises(ValueError):
        evaluate_model(model, X, np.array([0]))


def test_save_and_load_model_normal(tmp_path):
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.9, 0.1]])
    y = np.array([0, 1, 0, 1])
    model, _ = train_model(X, y, log_to_mlflow=False)
    path = tmp_path / "model.joblib"

    save_model(model, str(path))
    loaded = load_model(str(path))
    assert path.exists()
    assert np.array_equal(model.predict(X), loaded.predict(X))


def test_load_model_edge_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))


def test_predict_normal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.1, 0.9], [0.8, 0.2]])
    y = np.array([0, 1, 0, 1])
    model, _ = train_model(X, y, log_to_mlflow=False)
    joblib.dump(model, tmp_path / "model.joblib")

    preds = predict(X[:2], model_path=str(tmp_path / "model.joblib"))
    assert len(preds) == 2
