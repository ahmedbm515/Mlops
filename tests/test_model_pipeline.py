"""Tests unitaires de model_pipeline.py (sur un petit jeu de données synthétique)."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture()
def csv_path(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "RowNumber": range(n),
            "CustomerId": range(n),
            "Surname": ["X"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.random(n) * 100000,
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.random(n) * 100000,
            "Exited": rng.integers(0, 2, n),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_shapes(csv_path):
    x_train, x_test, y_train, y_test = prepare_data(csv_path)
    assert len(x_train) == 160 and len(x_test) == 40
    assert x_train.shape[1] == 9
    assert "Surname" not in x_train.columns


def test_prepare_data_missing_file():
    with pytest.raises(FileNotFoundError):
        prepare_data("inexistant.csv")


def test_train_and_evaluate(csv_path):
    x_train, x_test, y_train, y_test = prepare_data(csv_path)
    model = train_model(x_train, y_train, n_estimators=10)
    metrics = evaluate_model(model, x_test, y_test)
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_save_and_load_model(csv_path, tmp_path):
    x_train, x_test, y_train, _ = prepare_data(csv_path)
    model = train_model(x_train, y_train, n_estimators=10)
    path = str(tmp_path / "m.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_test) == model.predict(x_test)).all()
