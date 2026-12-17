"""Verify holdout isolation, frozen inference and artifact regeneration."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.evaluation import phase2_supervised as exp
from src.inference import application as app
from src.utils.config import load_config
from tests.test_task5_decision_tree import bookings


@pytest.fixture
def run(tmp_path, monkeypatch):
    data = bookings(n=160)
    root = tmp_path / "outputs/task3_6"
    artifacts = tmp_path / "artifacts/task3_6"
    data_path = tmp_path / "data/raw/H2.csv"
    data_path.parent.mkdir(parents=True)
    data_path.write_text("synthetic test fixture")
    monkeypatch.setattr(exp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(exp, "ROOT", root)
    monkeypatch.setattr(exp, "ARTIFACTS", artifacts)
    monkeypatch.setattr(exp, "load_h2", lambda p: (data, {"retained_rows": len(data)}))
    monkeypatch.setattr(exp, "settings", lambda: {"threads": 1, "pca": {"logistic_C": [.1, 1.], "variance": [.9, .95]}})
    return data, root, artifacts


def test_training_and_projection_do_not_read_final_test(run, monkeypatch):
    data, root, artifacts = run
    train, val, test, _, _ = exp.protocol(data, "classification", load_config())
    seen = []
    original_fit, original_predict = Pipeline.fit, Pipeline.predict
    original_probability = Pipeline.predict_proba

    def track(X):
        if isinstance(X, pd.DataFrame):
            seen.append(set(X.index))

    def fit(self, X, y=None, **kwargs):
        track(X)
        return original_fit(self, X, y, **kwargs)

    def predict(self, X, **kwargs):
        track(X)
        return original_predict(self, X, **kwargs)

    def predict_proba(self, X, **kwargs):
        track(X)
        return original_probability(self, X, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(Pipeline, "predict", predict)
    monkeypatch.setattr(Pipeline, "predict_proba", predict_proba)
    meta = exp.develop_one("classification", "logistic", "pca")
    assert all(rows.isdisjoint(test) for rows in seen)
    assert set(train) in seen and set(val) in seen
    assert meta["test_evaluated_during_development"] is False
    assert meta["variants"]["tuned"]["explained_variance"] >= .9
    assert (root / "logistic_classification_pca_search.csv").exists()
    model = exp.load_model(meta)
    assert len(model.predict(data.loc[val, meta["raw_features"]])) == len(val)


def test_final_test_is_idempotent_and_checks_artifacts(run, monkeypatch):
    data, root, artifacts = run
    meta = exp.develop_one("classification", "logistic")
    with pytest.raises(RuntimeError, match="Freeze"):
        exp.final_evaluate()
    exp.write_json(root / "deployment.json", {"fixture": "choices frozen before scoring"})
    model_file = artifacts / "logistic_classification_original_tuned.joblib"
    contents = model_file.read_bytes()
    model_file.write_bytes(contents + b"modified")
    with pytest.raises(ValueError, match="differs"):
        exp.final_evaluate()
    model_file.write_bytes(contents)
    result = exp.final_evaluate()
    assert len(result["results"]) == 2
    monkeypatch.setattr(exp, "load_h2", lambda p: pytest.fail("Repeated final evaluation must use its ledger"))
    assert exp.final_evaluate() == result
    # Even a new model family cannot be developed after the test ledger is written.
    with pytest.raises(RuntimeError, match="Final test"):
        exp.develop_one("classification", "logistic", "lda")


def test_rebuild_from_frozen_parameters_and_saved_inference_never_fits(run, monkeypatch):
    data, root, artifacts = run
    meta = exp.develop_one("classification", "logistic")
    expected = exp.load_model(meta).predict_proba(data[meta["raw_features"]])
    for path in artifacts.glob("*.joblib"):
        path.unlink()
    exp.rebuild()
    actual = exp.load_model(meta).predict_proba(data[meta["raw_features"]])
    np.testing.assert_allclose(expected, actual, rtol=1e-6)
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **kw: pytest.fail("Inference must not fit"))
    records = data[meta["raw_features"]].iloc[:2].to_dict(orient="records")
    result = app.predict(records, "classification", "logistic")
    assert len(result["predictions"]) == 2
    assert all(0 <= r["P_canceled"] <= 1 for r in result["predictions"])


@pytest.mark.parametrize("value", [float("inf"), -1, "bad"])
def test_invalid_input_is_rejected_before_loading_models(value):
    record = bookings(n=80).drop(columns="IsCanceled").iloc[0].to_dict()
    record["LeadTime"] = value
    with pytest.raises(ValueError):
        app.predict(record)
