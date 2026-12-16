import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LinearRegression
from src.regression.linear_phase2 import build_pipeline
from src.clustering.kmeans_phase2 import validate_inputs, select_best
from src.evaluation.task1_protocol import supervised_split
from src.preprocessing.booking import task_features, CATEGORICAL


def example(n=24):
    return pd.DataFrame({c: (["A"] * (n-1) + ["RARE"] if c in CATEGORICAL else np.arange(n, dtype=float)+1)
                         for c in task_features("regression")})


def test_linear_training_statistics_and_unseen_category():
    X = example()
    X.loc[0, "LeadTime"] = np.nan
    model = build_pipeline().fit(X, np.arange(len(X)) + 70.)
    unseen = X.iloc[[0]].copy()
    unseen["Country"], unseen["Meal"] = "NEVER_SEEN", "NEW_MEAL"
    pre = model.named_steps["preprocessing"]
    countries = pre.named_steps["features"].top_countries_.copy()
    stats = pre.named_steps["columns"].named_transformers_["numeric"].named_steps["impute"].statistics_.copy()
    assert np.isfinite(model.predict(unseen)).all()
    assert pre.named_steps["features"].top_countries_ == countries
    np.testing.assert_array_equal(stats, pre.named_steps["columns"].named_transformers_["numeric"].named_steps["impute"].statistics_)
    assert isinstance(model.named_steps["model"], LinearRegression)


def test_shared_split_matches_existing_test_first_policy():
    from sklearn.model_selection import train_test_split
    config = {"random_seed": 42, "split": {"train_size": .7, "val_size": .15, "test_size": .15, "cv_folds": 5}}
    df = pd.DataFrame(index=np.arange(100))
    train, validation, test, cv, assignments = supervised_split(df, config)
    development, expected_test = train_test_split(df.index, test_size=.15, random_state=42)
    expected_train, expected_val = train_test_split(development, test_size=.15/.85, random_state=42)
    for actual, expected in zip((train, validation, test), (expected_train, expected_val, expected_test)):
        np.testing.assert_array_equal(actual, expected)
    assert not (set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test))
    assert all(set(fit).isdisjoint(held) for fit, held in cv)
    assert assignments.loc[test, "cv_fold"].eq(0).all()


def test_kmeans_rejects_outcome_inputs_and_degenerate_selection():
    with pytest.raises(ValueError):
        validate_inputs(["Adults", "ADR"])
    with pytest.raises(ValueError):
        validate_inputs(["IsCanceled"])
    table = pd.DataFrame([
        {"n_clusters": 2, "init": "random", "silhouette": .8, "davies_bouldin": .1, "min_cluster_fraction": .0001},
        {"n_clusters": 3, "init": "k-means++", "silhouette": .5, "davies_bouldin": .8, "min_cluster_fraction": .1},
    ])
    assert select_best(table, .01).n_clusters == 3
    with pytest.raises(ValueError):
        select_best(table.iloc[:1], .01)


def test_final_evaluation_reuses_ledger_without_loading_test_data(tmp_path, monkeypatch):
    from src.regression import linear_phase2
    from src.evaluation.task1_protocol import save_json
    saved = {"results": [{"version": "baseline", "MAE": 12.}], "test_rows": 5}
    save_json(tmp_path / "linear_final_test.json", saved)
    monkeypatch.setattr(linear_phase2, "directories", lambda: {"tables": tmp_path})
    def forbid():
        raise AssertionError("A repeated final evaluation must not access raw/test data.")
    monkeypatch.setattr(linear_phase2, "context", forbid)
    assert linear_phase2.final_evaluate() == saved


def test_inference_rejects_missing_schema_before_loading_model():
    from src.inference.task1 import predict_bookings
    # Use the repository's frozen schema when available; no fitted model is needed.
    from src.evaluation.task1_protocol import directories
    if not (directories()["tables"] / "linear_frozen_selection.json").exists():
        pytest.skip("Run metadata is optional in a source-only checkout")
    with pytest.raises(ValueError, match="Missing required input columns"):
        predict_bookings([{"Adults": 2}], "regression")
