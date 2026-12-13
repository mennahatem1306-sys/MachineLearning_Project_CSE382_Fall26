"""Task 5 Phase 2 Decision Tree: protocol, test isolation, freeze/final test, outputs and inference."""

import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.classification import decision_tree_phase2 as dt2
from src.inference import task5
from src.preprocessing.booking import CATEGORICAL, DROP_REASONS, ENGINEERED, task_features
from src.utils.config import load_config
from src.utils.task5 import task5_config
from tests.test_xgb_preprocessing import example


def bookings(n=240, seed=0):
    rng = np.random.default_rng(seed)
    df = example("classification", n=n)
    df["LeadTime"] = rng.integers(0, 300, n).astype(float)
    df["Adults"] = rng.integers(1, 4, n).astype(float)
    for column in CATEGORICAL:
        df[column] = rng.choice(["A", "B", "C"], n)
    df["IsCanceled"] = ((df["LeadTime"] > 150) ^ (rng.random(n) < 0.1)).astype(int)
    df.iloc[n // 2:n // 2 + 20] = df.iloc[:20].to_numpy()  # 20 exact duplicate rows
    df.index += 1000
    return df


def small_t5():
    t5 = copy.deepcopy(task5_config())
    t5["decision_tree"]["search"] = {"n_iter": 3, "space": {"max_depth": [2, 3, None], "min_samples_leaf": [1, 5],
                                                            "class_weight": [None, "balanced"]}}
    return t5


@pytest.fixture
def developed(tmp_path):
    df = bookings()
    result = dt2.develop(df=df, root=tmp_path, t5=small_t5(), n_jobs=1)
    return df, tmp_path, result


def test_target_and_feature_exclusions():
    features = task_features("classification")
    for column in ["IsCanceled", "ReservationStatus", "ReservationStatusDate", "ADR", "DepositType"]:
        assert column not in features
    assert {"ADR", "DepositType", "ReservationStatus", "ReservationStatusDate"} <= set(DROP_REASONS["classification"])


def test_development_never_touches_test_rows(tmp_path, monkeypatch):
    df = bookings()
    seen = []
    original_fit, original_proba = Pipeline.fit, Pipeline.predict_proba

    def fit(self, X, y=None, **kw):
        seen.append(("fit", set(X.index)))
        return original_fit(self, X, y, **kw)

    def predict_proba(self, X, **kw):  # same name: scikit-learn scorers look the method up by name
        seen.append(("predict", set(X.index)))
        return original_proba(self, X, **kw)

    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(Pipeline, "predict_proba", predict_proba)
    dt2.develop(df=df, root=tmp_path, t5=small_t5(), n_jobs=1)
    y = df["IsCanceled"].astype(int)
    train, validation, test = dt2.shared_split(df, y, load_config())
    assert all(rows.isdisjoint(test) for _, rows in seen)
    assert ("fit", set(train)) in seen  # baseline fit and search refit use exactly the training split


def test_outputs_metrics_and_freeze(developed):
    _, root, result = developed
    tables, figures = root / "outputs/task5/tables", root / "outputs/task5/figures"
    for name in ["baseline_metrics.csv", "tuned_metrics.csv", "cv_results.csv", "search.csv",
                 "feature_importance.csv", "feature_importance_encoded.csv", "metadata.json",
                 "frozen_selection.json", "group_sensitivity.csv"]:
        assert (tables / f"task_5_decision_tree_{name}").stat().st_size > 0, name
    assert (tables / "task_5_duplicate_audit.json").exists()
    for name in ["confusion_matrices", "roc_pr", "feature_importance", "comparison", "search"]:
        assert (figures / f"task_5_decision_tree_{name}.png").stat().st_size > 0, name
    metrics = pd.read_csv(tables / "task_5_decision_tree_tuned_metrics.csv", index_col="metric")
    assert {"accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"} == set(metrics.index)
    meta = json.loads((tables / "task_5_decision_tree_metadata.json").read_text())
    frozen = json.loads((tables / "task_5_decision_tree_frozen_selection.json").read_text())
    assert meta["test_evaluated"] is False and frozen["test_evaluated"] is False
    assert frozen["selected"] == ("tuned" if result["tuned"]["f1"] > result["baseline"]["f1"] else "baseline")
    assert meta["tuned"]["best_params"] == {k.removeprefix("model__"): v for k, v in result["best_params"].items()}
    assert len(pd.read_csv(tables / "task_5_decision_tree_cv_results.csv")) == 10  # 2 models x 5 folds
    assert not (tables / "task_5_decision_tree_final_test.json").exists()


def test_search_is_reproducible(developed, tmp_path_factory):
    df, _, first = developed
    second = dt2.develop(df=df, root=tmp_path_factory.mktemp("again"), t5=small_t5(), n_jobs=1)
    assert first["best_params"] == second["best_params"] and first["tuned"] == second["tuned"]


def test_final_test_requires_freeze_and_runs_once(tmp_path):
    df = bookings()
    with pytest.raises(RuntimeError, match="freeze"):
        dt2.final_test(df=df, root=tmp_path)
    dt2.develop(df=df, root=tmp_path, t5=small_t5(), n_jobs=1)
    first = dt2.final_test(df=df, root=tmp_path)
    assert set(first["metrics"]) == {"baseline", "tuned"} and first["selected_before_test"] in first["metrics"]
    assert dt2.final_test(df=df, root=tmp_path) == first  # saved ledger, not a re-evaluation
    with pytest.raises(RuntimeError, match="final test"):
        dt2.develop(df=df, root=tmp_path, t5=small_t5(), n_jobs=1)


def test_feature_importance_maps_to_input_columns(developed):
    _, root, _ = developed
    grouped = pd.read_csv(root / "outputs/task5/tables/task_5_decision_tree_feature_importance.csv")
    assert set(grouped["input_column"]) <= set(task_features("classification")) | set(ENGINEERED)
    assert np.isclose(grouped["importance"].sum(), 1.0)


def test_duplicate_audit_counts(developed):
    df, root, _ = developed
    audit = json.loads((root / "outputs/task5/tables/task_5_duplicate_audit.json").read_text())
    assert audit["exact_duplicate_source_rows"] == int(df.duplicated().sum()) >= 20
    assert audit["distinct_input_vectors"] == df[task_features("classification")].drop_duplicates().shape[0]
    assert "not evidence of target leakage" in audit["interpretation"]
    assert "test labels are not read" in audit["test"]["note"]


def test_inference_handles_missing_and_unseen_values(developed):
    df, root, _ = developed
    records = df[task_features("classification")].head(3).to_dict(orient="records")
    records[0]["LeadTime"], records[0]["Meal"] = None, None
    records[1]["Country"], records[1]["MarketSegment"], records[1]["Agent"] = "ZZZ", "NeverSeen", 9.0
    records[2]["extra_key"] = "ignored"
    response = task5.predict_cancellation(records, root=root)
    assert response["model"] == "decision_tree" and response["threshold"] == 0.5
    assert len(response["predictions"]) == 3
    for p in response["predictions"]:
        assert p["IsCanceled_pred"] in (0, 1) and 0 <= p["P_canceled"] <= 1
        assert p["IsCanceled_pred"] == int(p["P_canceled"] > 0.5)
    assert task5.predict_cancellation(records[0], variant="baseline", root=root)["variant"] == "baseline"


def test_input_validation_errors():
    good = {c: 1 for c in task_features("classification")}
    for c in CATEGORICAL:
        good[c] = "A"
    with pytest.raises(ValueError, match="No booking"):
        task5.validate_bookings([])
    with pytest.raises(ValueError, match="Missing required"):
        task5.validate_bookings({k: v for k, v in good.items() if k != "LeadTime"})
    with pytest.raises(ValueError, match="numeric"):
        task5.validate_bookings({**good, "LeadTime": "soon"})
    with pytest.raises(ValueError, match="non-negative"):
        task5.validate_bookings({**good, "Babies": -1})
    with pytest.raises(ValueError, match="Adults"):
        task5.validate_bookings({**good, "Adults": 0})
    assert list(task5.validate_bookings(good).columns) == task_features("classification")


def test_missing_or_mismatched_artifacts(developed, tmp_path_factory):
    _, root, _ = developed
    with pytest.raises(task5.Task5ArtifactError):
        task5.load_decision_tree(root=tmp_path_factory.mktemp("empty"))
    path = root / "artifacts/task5/task_5_decision_tree_tuned.joblib"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(task5.Task5ArtifactError, match="does not match"):
        task5.load_decision_tree(variant="tuned", root=root)


def test_rebuild_on_a_fresh_clone(developed, tmp_path_factory):
    df, root, _ = developed
    clone = tmp_path_factory.mktemp("clone")
    shutil.copytree(root / "outputs", clone / "outputs")  # committed results, but no fitted pipelines
    dt2.final_test(df=df, root=root)
    shutil.copy(root / "outputs/task5/tables" / dt2.FINAL, clone / "outputs/task5/tables" / dt2.FINAL)
    before = {p.name: p.read_bytes() for p in (clone / "outputs/task5/tables").iterdir()}
    with pytest.raises(task5.Task5ArtifactError, match="--rebuild-artifacts"):
        task5.load_decision_tree(root=clone)

    dt2.rebuild_artifacts(df=df, root=clone)
    records = df[task_features("classification")].to_dict(orient="records")
    for variant in ("baseline", "tuned"):
        assert task5.predict_cancellation(records, variant, clone) == task5.predict_cancellation(records, variant, root)
    assert {p.name: p.read_bytes() for p in (clone / "outputs/task5/tables").iterdir()} == before
    with pytest.raises(RuntimeError, match="already exist"):
        dt2.rebuild_artifacts(df=df, root=clone)


def test_rebuild_saves_nothing_when_recorded_metrics_differ(developed, tmp_path_factory):
    df, root, _ = developed
    clone = tmp_path_factory.mktemp("clone")
    shutil.copytree(root / "outputs", clone / "outputs")
    path = clone / "outputs/task5/tables/task_5_decision_tree_metadata.json"
    meta = json.loads(path.read_text())
    meta["tuned"]["validation"]["f1"] += 0.01
    path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="does not reproduce"):
        dt2.rebuild_artifacts(df=df, root=clone)
    assert not list((clone / "artifacts/task5").iterdir())


def test_all_optional_values_unknown_still_predicts(developed):
    _, root, _ = developed
    response = task5.predict_cancellation({c: None for c in task_features("classification")}, root=root)
    assert json.loads(json.dumps(response)) == response and 0 <= response["predictions"][0]["P_canceled"] <= 1


def test_incompatible_library_version_is_explained(developed, monkeypatch):
    _, root, _ = developed
    monkeypatch.setattr(task5.joblib, "load", lambda path: (_ for _ in ()).throw(TypeError("__cinit__() takes ...")))
    with pytest.raises(task5.Task5ArtifactError, match="cannot be loaded with scikit-learn .* was saved"):
        task5.load_decision_tree(root=root)
