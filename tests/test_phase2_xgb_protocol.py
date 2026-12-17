"""Task 3's standalone holdout and frozen-artifact contract."""

import json

import pytest
from sklearn.pipeline import Pipeline

from src.evaluation import phase2_supervised as exp
from src.utils.config import load_config
from tests.test_task5_decision_tree import bookings


def test_xgboost_development_holdout_freeze_and_rebuild(tmp_path, monkeypatch):
    data = bookings(n=160)
    path = tmp_path / "data/raw/H2.csv"
    path.parent.mkdir(parents=True)
    path.write_text("test data identity")
    monkeypatch.setattr(exp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(exp, "ROOT", tmp_path / "outputs/task3_6")
    monkeypatch.setattr(exp, "ARTIFACTS", tmp_path / "artifacts/task3_6")
    monkeypatch.setattr(exp, "load_h2", lambda p: (data, {"retained_rows": len(data)}))
    monkeypatch.setattr(exp, "settings", lambda: {"threads": 1, "xgboost": {
        "n_iter": 1, "space": {"model__n_estimators": [5], "model__max_depth": [2]}}})
    train, val, test, _, _ = exp.protocol(data, "classification", load_config())
    seen = []
    original = Pipeline.fit

    def fit(self, X, y=None, **kw):
        if hasattr(X, "index"):
            seen.append(set(X.index))
        return original(self, X, y, **kw)

    monkeypatch.setattr(Pipeline, "fit", fit)
    meta = exp.develop_one("classification")
    assert all(rows.isdisjoint(test) for rows in seen)
    assert set(train) in seen
    assert meta["test_evaluated_during_development"] is False
    # Task 3 final evaluation does not depend on Task 6's application or deployment file.
    result = exp.final_evaluate("task3")
    assert len(result["results"]) == 2
    assert result["deployment_sha256"] is None
    assert exp.final_evaluate("task3") == result
    model_path = exp.ARTIFACTS / f"{meta['name']}_{meta['selected']}.joblib"
    original_bytes = model_path.read_bytes()
    model_path.write_bytes(original_bytes + b"changed")
    with pytest.raises(ValueError, match="differs"):
        exp.load_model(meta)
    model_path.unlink()
    exp.rebuild()
    assert exp.load_model(meta).predict(data.loc[val, meta["raw_features"]]).shape == (len(val),)


def test_cross_platform_text_hash_accepts_only_line_ending_changes(tmp_path):
    path = tmp_path / "example.csv"
    path.write_bytes(b"x,y\r\n1,2\r\n")
    windows_hash = exp.digest(path)
    canonical_hash = exp.text_digest(path)
    path.write_bytes(b"x,y\n1,2\n")
    assert exp.matches_text_digest(path, windows_hash)
    assert exp.matches_text_digest(path, canonical_hash)
    path.write_bytes(b"x,y\n1,3\n")
    assert not exp.matches_text_digest(path, windows_hash)
