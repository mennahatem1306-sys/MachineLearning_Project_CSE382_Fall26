"""Task 4 (Logistic Regression + LDA): pipeline shape, holdout isolation, frozen reuse."""

import functools
import json

import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification import logistic_phase2 as t4
from src.evaluation import phase2_supervised as exp
from src.preprocessing.booking import task_features, TARGETS
from src.utils.config import load_config
from tests.test_task5_decision_tree import bookings

SMALL = {
    "threads": 1, "n_jobs": 1, "max_iter": 2000,
    "baseline": {"C": 1.0, "pca_variance": 0.95, "lda_solver": "svd"},
    "logistic_grid": {"model__solver": ["liblinear"], "model__C": [0.1, 1.0],
                      "model__l1_ratio": [0.0], "model__class_weight": [None, "balanced"]},
    "pca_grid": {"projection__n_components": [0.9, 0.95]},
    "lda_grid": [{"projection__solver": ["svd"]}],
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    data = bookings(n=200)
    data_path = tmp_path / "H2.csv"
    data_path.write_text("synthetic fixture")
    monkeypatch.setattr(exp, "PROJECT_ROOT", tmp_path)  # no reference split file to compare against
    monkeypatch.setattr(t4, "ROOT", tmp_path / "outputs/task4")
    monkeypatch.setattr(t4, "ARTIFACTS", tmp_path / "artifacts/task4")
    monkeypatch.setattr(t4, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(t4, "settings", lambda: SMALL)

    def load_data():
        config = load_config()
        train, val, test, cv, assignments = exp.protocol(data, "classification", config)
        X, y = data[task_features("classification")], data[TARGETS["classification"]]
        return config, data_path, data, {"retained_rows": len(data)}, train, val, test, cv, assignments, X, y

    monkeypatch.setattr(t4, "load_data", load_data)
    return data, load_data()


def test_pipelines_put_projection_between_scaling_and_model():
    assert [n for n, _ in t4.build_pipeline("original", SMALL).steps] == ["preprocessing", "scaling", "model"]
    assert isinstance(t4.build_pipeline("pca", SMALL).named_steps["projection"], PCA)
    lda = t4.build_pipeline("lda", SMALL).named_steps["projection"]
    assert isinstance(lda, LinearDiscriminantAnalysis) and lda.n_components == 1
    assert t4.candidate_count(t4.search_space("pca", SMALL)) == 8
    assert t4.candidate_count(t4.search_space("lda", SMALL)) == 4


def test_development_never_touches_final_test(run, monkeypatch):
    data, (_, _, _, _, train, val, test, *_rest) = run
    seen = []
    for method in ("fit", "predict", "predict_proba"):
        original = getattr(Pipeline, method)

        @functools.wraps(original)
        def tracked(self, X, *args, _original=original, **kwargs):
            if isinstance(X, pd.DataFrame):
                seen.append(set(X.index))
            return _original(self, X, *args, **kwargs)
        monkeypatch.setattr(Pipeline, method, tracked)
    t4.develop()
    assert seen and all(rows.isdisjoint(test) for rows in seen)
    assert set(train) in seen and set(val) in seen
    lda = json.loads((t4.ROOT / "logistic_lda_frozen.json").read_text())
    assert lda["variants"]["tuned"]["components"] == 1
    assert lda["test_evaluated_during_development"] is False
    assert (t4.ROOT / "comparison.csv").exists()


def test_frozen_runs_are_reused_and_final_test_is_recorded_once(run):
    data, loaded = run
    t4.develop()
    before = (t4.ROOT / "logistic_original_frozen.json").read_text()
    t4.develop()  # second call must preserve, not re-search
    assert (t4.ROOT / "logistic_original_frozen.json").read_text() == before
    t4.final_test()
    saved = (t4.ROOT / "final_test_metrics.csv").read_text()
    t4.final_test()
    assert (t4.ROOT / "final_test_metrics.csv").read_text() == saved
    with pytest.raises(RuntimeError, match="final test"):
        (t4.ROOT / "logistic_pca_frozen.json").unlink()
        t4.develop(("pca",))
