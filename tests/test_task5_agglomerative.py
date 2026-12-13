"""Task 5 Phase 2 Agglomerative: protocol, selection rule, metric consistency, row IDs, stability, loader."""

import copy
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_score

from src.clustering import agglomerative as agg
from src.clustering import agglomerative_phase2 as agg2
from src.inference import task5
from src.utils.task5 import task5_config

SIX = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies"]


def bookings(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "LeadTime": rng.integers(0, 300, n).astype(float), "StaysInWeekendNights": rng.integers(0, 3, n),
        "StaysInWeekNights": rng.integers(0, 6, n), "Adults": rng.integers(1, 4, n),
        "Children": rng.choice([0.0, 1.0, 2.0], n, p=[.85, .1, .05]), "Babies": rng.choice([0, 1], n, p=[.97, .03]),
        "ADR": rng.gamma(9, 12, n).round(2), "MarketSegment": rng.choice(["Online TA", "Groups", "Direct"], n),
        "CustomerType": rng.choice(["Transient", "Contract"], n), "DepositType": rng.choice(["No Deposit", "Non Refund"], n),
        "Meal": rng.choice(["BB", "HB"], n), "IsRepeatedGuest": rng.integers(0, 2, n),
        "TotalOfSpecialRequests": rng.integers(0, 3, n), "IsCanceled": rng.integers(0, 2, n)})
    df.index += 7000
    return df


def small_t5():
    t5 = copy.deepcopy(task5_config())
    s = t5["agglomerative"]
    s.update(sample_size=150, stability_runs=3, dendrogram_leaves=10)
    s["search"].update(n_clusters=[2, 3, 4], linkage=["ward", "average", "single"], metric=["euclidean", "cosine"])
    return t5


@pytest.fixture
def ran(tmp_path):
    df = bookings()
    results, stability = agg2.run(df=df, root=tmp_path, t5=small_t5())
    return df, tmp_path, results, stability


def test_protocol_features_and_outcome_exclusion(tmp_path):
    assert task5_config()["agglomerative"]["features"] == SIX
    t5 = small_t5()
    t5["agglomerative"]["features"] = SIX + ["IsCanceled"]
    with pytest.raises(ValueError, match="Outcome"):
        agg2.run(df=bookings(), root=tmp_path, t5=t5)


def test_preprocessor_log1p_switch_keeps_phase1_default():
    assert "log1p" in agg.build_preprocessor().named_steps
    assert "log1p" not in agg.build_preprocessor(log1p=False).named_steps


def test_search_respects_ward_and_size_floor_and_selects_by_own_metric(ran):
    _, root, results, _ = ran
    grid = pd.read_csv(root / "outputs/task5/tables/task_5_agglomerative_search.csv")
    assert not ((grid["linkage"] == "ward") & (grid["metric"] != "euclidean")).any()
    floor = small_t5()["agglomerative"]["search"]["min_cluster_fraction"]
    eligible = grid[grid["min_cluster_fraction"] >= floor].dropna(subset=["silhouette_fit_metric"])
    best = eligible.sort_values(["silhouette_fit_metric", "davies_bouldin"], ascending=[False, True]).iloc[0]
    assert results["optimized"]["params"] == {"n_clusters": int(best["n_clusters"]), "linkage": best["linkage"],
                                              "metric": best["metric"]}
    assert results["optimized"]["min_cluster_fraction"] >= floor


def test_metric_matches_the_models_distance(ran):
    _, root, results, _ = ran
    labels = pd.read_csv(root / "outputs/task5/tables/task_5_agglomerative_cluster_labels.csv", index_col="source_row")
    pre = joblib.load(root / "artifacts/task5/task_5_agglomerative_preprocessor.joblib")
    X = pre.transform(labels[SIX])
    for name, r in results.items():
        metric = r["params"]["metric"]
        assert np.isclose(silhouette_score(X, labels[f"{name}_cluster"], metric=metric), r[f"silhouette_{metric}"])


def test_sample_and_row_ids_are_reproducible(ran, tmp_path_factory):
    df, root, _, _ = ran
    labels_file = root / "outputs/task5/tables/task_5_agglomerative_cluster_labels.csv"
    labels = pd.read_csv(labels_file, index_col="source_row")
    assert list(labels.index) == list(agg.draw_sample(df, 150, 42).index) and set(labels.index) <= set(df.index)
    again = tmp_path_factory.mktemp("again")
    agg2.run(df=df, root=again, t5=small_t5())
    assert labels_file.read_text() == (again / "outputs/task5/tables/task_5_agglomerative_cluster_labels.csv").read_text()


def test_stability_runs_are_reported_and_reproducible(ran, tmp_path_factory):
    df, root, _, stability = ran
    for name in ("baseline", "optimized"):
        runs = stability[name]["per_run"]
        assert [r["seed"] for r in runs] == [43, 44, 45]
        assert {"mean", "median", "std", "min", "max"} <= set(stability[name]["summary"])
    _, again = agg2.run(df=df, root=tmp_path_factory.mktemp("again"), t5=small_t5())
    assert again == stability


def test_metadata_and_outputs(ran):
    _, root, _, _ = ran
    tables, figures = root / "outputs/task5/tables", root / "outputs/task5/figures"
    meta = json.loads((tables / "task_5_agglomerative_metadata.json").read_text())
    assert meta["predict_supported"] is False and meta["test_split_used"] is False and meta["features"] == SIX
    assert meta["sample"]["size"] == 150 and meta["sample"]["seed"] == 42
    profiles = pd.read_csv(tables / "task_5_agglomerative_cluster_profiles.csv")
    assert set(profiles["configuration"]) == {"baseline", "optimized"} and "IsCanceled_rate_posthoc" in profiles
    for name in ["cluster_sizes", "dendrogram", "pca_2d", "search_silhouette", "metrics_comparison"]:
        assert (figures / f"task_5_agglomerative_{name}.png").stat().st_size > 0


def test_results_loader_and_no_unseen_prediction(ran, tmp_path_factory):
    _, root, results, _ = ran
    loaded = task5.load_agglomerative_results(root=root)
    assert loaded["predict_supported"] is False and "cannot assign unseen" in loaded["note"]
    assert loaded["optimized"]["params"] == results["optimized"]["params"]
    assert loaded["labels"].index.name == "source_row" and len(loaded["figures"]) == 5
    assert not any(name.startswith("predict_cluster") for name in dir(task5))
    with pytest.raises(task5.Task5ArtifactError):
        task5.load_agglomerative_results(root=tmp_path_factory.mktemp("empty"))


def test_rebuild_restores_the_preprocessor_and_checks_saved_labels(ran, tmp_path_factory):
    df, root, _, _ = ran
    clone = tmp_path_factory.mktemp("clone")
    shutil.copytree(root / "outputs", clone / "outputs")
    before = {p: p.read_bytes() for p in (clone / "outputs").rglob("*") if p.is_file()}
    path = agg2.rebuild_artifacts(df=df, root=clone)["preprocessor"]
    original = joblib.load(root / "artifacts/task5/task_5_agglomerative_preprocessor.joblib")
    assert np.array_equal(joblib.load(path).transform(df[SIX]), original.transform(df[SIX]))
    assert all(p.read_bytes() == content for p, content in before.items())
    with pytest.raises(RuntimeError, match="already exists"):
        agg2.rebuild_artifacts(df=df, root=clone)


def test_rebuild_saves_nothing_when_labels_differ(ran, tmp_path_factory):
    df, root, _, _ = ran
    clone = tmp_path_factory.mktemp("clone")
    shutil.copytree(root / "outputs", clone / "outputs")
    path = clone / "outputs/task5/tables/task_5_agglomerative_cluster_labels.csv"
    labels = pd.read_csv(path, index_col="source_row")
    labels.iloc[0, -1] += 1
    labels.to_csv(path)
    with pytest.raises(RuntimeError, match="not reproduced"):
        agg2.rebuild_artifacts(df=df, root=clone)
    assert not list((clone / "artifacts/task5").iterdir())
