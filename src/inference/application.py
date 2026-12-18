"""Phase 2 CLI: data analysis, comparison, saved inference, tuning and clustering."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation import phase2_supervised as experiments
from src.inference.task5 import validate_bookings
from src.preprocessing.booking import load_h2, build_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_deployment():
    destination = experiments.ROOT / "deployment.json"
    deployment = read_json(destination)
    for source, expected in deployment["candidate_sources_sha256"].items():
        if experiments.text_digest(PROJECT_ROOT / source) != expected:
            raise ValueError(f"Frozen model comparison source changed: {source}")
    final = experiments.ROOT / "final_test.json"
    if final.exists() and read_json(final)["deployment_sha256"] != experiments.text_digest(destination):
        raise ValueError("Deployment selection changed after final test scoring")
    return deployment


def candidates():
    """Only compare supervised runs that adopt the saved team rows/folds/features.

    PCA/LDA models use the same raw inputs and CV; their transformations are fold-fitted.
    Scores for tuned candidates are selection CV, not nested unbiased estimates.
    """
    rows = []
    for path in sorted(experiments.ROOT.glob("*_frozen.json")):
        meta = read_json(path)
        for version, info in meta["variants"].items():
            metric = meta["selection_metric"]
            rows.append({"name": meta["name"], "task": meta["task"], "version": version,
                         "metric": metric, "cv_mean": info["cv"][metric]["mean"],
                         "cv_std": info["cv"][metric]["std"], "validation": info["validation"][metric],
                         "source": str(path.relative_to(PROJECT_ROOT))})
    linear_path = PROJECT_ROOT / "outputs/task1/tables/linear_metrics.csv"
    if linear_path.exists():
        frame = pd.read_csv(linear_path)
        for version in ("baseline", "tuned"):
            part = frame.loc[frame.version.eq(version)].set_index("evaluation")
            rows.append({"name": "linear_regression", "task": "regression", "version": version,
                         "metric": "MAE", "cv_mean": part.loc["training_cv_mean", "MAE"],
                         "cv_std": part.loc["training_cv_std", "MAE"], "validation": part.loc["validation", "MAE"],
                         "source": str(linear_path.relative_to(PROJECT_ROOT))})
    for version in ("baseline", "tuned"):
        path = PROJECT_ROOT / f"outputs/task5/tables/task_5_decision_tree_{version}_metrics.csv"
        if path.exists():
            row = pd.read_csv(path, index_col="metric").loc["f1"]
            rows.append({"name": "decision_tree_classification", "task": "classification", "version": version,
                         "metric": "F1", "cv_mean": row.cv_mean, "cv_std": row.cv_std, "validation": row.validation,
                         "source": str(path.relative_to(PROJECT_ROOT))})
    for scaling in (False, True):
        path = PROJECT_ROOT / ("outputs/tables/knn_phase2_scaled_search.csv" if scaling else "outputs/tables/knn_phase2_search.csv")
        if path.exists():
            data = pd.read_csv(path)
            # Both handover tables explicitly identify every candidate and use the saved five folds.
            metric = "mean_cv_mae" if "mean_cv_mae" in data else "mean_test_score"
            sign = 1 if metric == "mean_cv_mae" else -1
            best = data.loc[(sign * data[metric]).idxmin()]
            base = data.loc[data.param_model__n_neighbors.eq(5) & data.param_model__weights.eq("uniform") &
                            data.param_model__metric.eq("euclidean")].iloc[0]
            for version, row in (("baseline", base), ("tuned", best)):
                rows.append({"name": "knn_scaled" if scaling else "knn_unscaled", "task": "regression", "version": version,
                             "metric": "MAE", "cv_mean": sign * row[metric],
                             "cv_std": row.get("std_cv_mae", row.get("std_test_score", None)), "validation": None,
                             "parameters": {"n_neighbors": int(row.param_model__n_neighbors), "weights": row.param_model__weights,
                                            "metric": row.param_model__metric},
                             "source": str(path.relative_to(PROJECT_ROOT))})
    return rows


def analyze():
    """Summarize the cleaned bookings and data-quality counts."""
    df, audit = load_h2(PROJECT_ROOT / load_config()["paths"]["raw_data"])
    numeric = df.select_dtypes(include="number")
    return {"dataset": "H2 City Hotel", "audit": audit, "columns": {c: str(df[c].dtype) for c in df},
            "missing": {c: int(v) for c, v in df.isna().sum().items()},
            "ADR_summary": df.ADR.describe().to_dict(), "cancellation_rate": float(df.IsCanceled.mean()),
            "numeric_summary": json.loads(numeric.describe().to_json()),
            "limitations": "Duplicate/related bookings cross random splits. Inputs are pre-arrival snapshots, not verified booking-time records."}


def select_models():
    """Choose models using training CV and save the selection."""
    destination = experiments.ROOT / "deployment.json"
    if destination.exists():
        return read_json(destination)
    if (experiments.ROOT / "final_test.json").exists():
        raise RuntimeError("Do not choose deployment models after final test evaluation")
    rows = candidates()
    if not any(r["name"] == "xgboost_classification_original" for r in rows):
        raise ValueError("Run python main.py phase2 develop --suite all first")
    # Verify row/fold/feature compatibility before selecting across families.
    for task in ("regression", "classification"):
        actual = pd.read_csv(experiments.ROOT / f"{task}_splits.csv", index_col="source_row")
        reference = pd.read_csv(PROJECT_ROOT / f"outputs/xgb_{task}_splits.csv", index_col="source_row")
        pd.testing.assert_frame_equal(actual, reference, check_dtype=False)
    linear = read_json(PROJECT_ROOT / "outputs/task1/tables/linear_frozen_selection.json")
    if not experiments.matches_text_digest(PROJECT_ROOT / "data/raw/H2.csv", linear["data_sha256"]):
        raise ValueError("Linear model data does not match")
    dt = read_json(PROJECT_ROOT / "outputs/task5/tables/task_5_decision_tree_frozen_selection.json")
    if not experiments.matches_text_digest(PROJECT_ROOT / "data/raw/H2.csv", dt["data_sha256"]):
        raise ValueError("Decision Tree model data does not match")
    selected = {}
    for task in ("regression", "classification"):
        choices = [r for r in rows if r["task"] == task]
        choice = sorted(choices, key=lambda r: (r["cv_mean"] if task == "regression" else -r["cv_mean"],
                                               r["version"] != "baseline", r["name"]))[0]
        selected[task] = choice
    result = {"rule": "Lowest training 5-fold CV MAE for ADR; highest training stratified 5-fold CV F1 for cancellation; baseline wins exact ties.",
              "selection_cv_is_not_nested": True, "test_used_for_selection": False,
              "prior_test_history": "The team has previously inspected scores on these shared holdouts.",
              "candidate_sources_sha256": {r["source"]: experiments.text_digest(PROJECT_ROOT / r["source"]) for r in rows},
              "models": selected, "candidates": rows}
    experiments.write_json(destination, result)
    pd.DataFrame([{k: v for k, v in r.items() if k != "parameters"} for r in rows]).to_csv(experiments.ROOT / "model_comparison.csv", index=False)
    return result


def load_selected(task, choice):
    """Load the chosen saved pipeline after checking its file."""
    name, version = choice["name"], choice["version"]
    if (experiments.ROOT / f"{name}_frozen.json").exists():
        return experiments.load_model(read_json(experiments.ROOT / f"{name}_frozen.json"), version)
    if name == "decision_tree_classification":
        from src.inference.task5 import load_decision_tree
        return load_decision_tree(version)[0]
    if name == "linear_regression":
        artifact = PROJECT_ROOT / f"artifacts/task1/linear_{version}.joblib"
        if not artifact.exists():
            raise FileNotFoundError("Run python main.py task1 --run-dir outputs/task1_reproduction, then use its explicit prediction interface.")
        frozen = read_json(PROJECT_ROOT / "outputs/task1/tables/linear_frozen_selection.json")
        if experiments.digest(artifact) != frozen["frozen_artifact_sha256"][version]:
            raise ValueError("Linear artifact does not match frozen selection")
        return joblib.load(artifact)
    if name.startswith("knn_"):
        path = experiments.ARTIFACTS / f"deployed_{name}_{version}.joblib"
        if not path.exists():
            raise FileNotFoundError("Regenerate the selected KNN: python main.py phase2 rebuild")
        verified = read_json(path.with_suffix(".verified.json"))
        if experiments.digest(path) != verified["sha256"]:
            raise ValueError("Selected KNN artifact changed")
        return joblib.load(path)
    raise ValueError(f"Unknown model {name}")


def rebuild_selected():
    """Rebuild only a selected KNN from frozen search results; never run a new search."""
    deployment = read_json(experiments.ROOT / "deployment.json")
    choice = deployment["models"]["regression"]
    if not choice["name"].startswith("knn_"):
        return
    source = PROJECT_ROOT / choice["source"]
    if experiments.text_digest(source) != deployment["candidate_sources_sha256"][choice["source"]]:
        raise ValueError("Frozen KNN search results changed")
    model = Pipeline([("preprocessing", build_preprocessor("regression")),
                      ("model", KNeighborsRegressor(**choice["parameters"]))])
    if choice["name"] == "knn_scaled":
        columns = model.named_steps["preprocessing"].named_steps["columns"]
        imputer = next(t for name, t, _ in columns.transformers if name == "numeric")
        columns.set_params(numeric=Pipeline([("impute", imputer), ("scale", StandardScaler())]))
    df, _ = load_h2(PROJECT_ROOT / "data/raw/H2.csv")
    meta = read_json(experiments.ROOT / "xgboost_regression_original_frozen.json")
    experiments.verify_context(meta, PROJECT_ROOT / "data/raw/H2.csv", load_config())
    split = pd.read_csv(experiments.ROOT / "regression_splits.csv", index_col="source_row")
    train = split.index[split.split.eq("train")]
    with threadpool_limits(limits=4):
        model.fit(df.loc[train, meta["raw_features"]], df.loc[train, "ADR"])
    path = experiments.ARTIFACTS / f"deployed_{choice['name']}_{choice['version']}.joblib"
    joblib.dump(model, path)
    experiments.write_json(path.with_suffix(".verified.json"), {"sha256": experiments.digest(path)})


def predict(records, task="regression", model="auto"):
    """Validate booking inputs and predict using a saved pipeline."""
    if task == "clustering":
        from src.inference.task1 import predict_bookings
        return predict_bookings(records, "clustering")
    X = validate_bookings(records)  # Same 20 raw inputs for regression and classification.
    for column in ("MarketSegment", "DistributionChannel"):
        if X[column].eq("Undefined").any():
            raise ValueError(f"{column}=Undefined is outside this model's training population")
    if model == "auto":
        deployment = checked_deployment()
        choice = deployment["models"][task]
    else:
        aliases = {"xgboost": f"xgboost_{task}_original", "logistic": "logistic_classification_original",
                   "logistic_pca": "logistic_classification_pca", "xgboost_pca": "xgboost_classification_pca",
                   "logistic_lda": "logistic_classification_lda"}
        name = aliases.get(model)
        if not name or (task == "regression" and model != "xgboost"):
            raise ValueError("That model is not supported for this task")
        meta = read_json(experiments.ROOT / f"{name}_frozen.json")
        choice = {"name": name, "version": meta["selected"]}
    pipeline = load_selected(task, choice)
    with threadpool_limits(limits=4):
        predicted = pipeline.predict(X)
        probabilities = pipeline.predict_proba(X)[:, 1] if task == "classification" else None
    predictions = ([{"ADR": float(v)} for v in predicted] if task == "regression" else
                   [{"IsCanceled": int(v), "P_canceled": float(p)} for v, p in zip(predicted, probabilities)])
    return {"task": task, "model": choice["name"], "version": choice["version"], "predictions": predictions,
            "prediction_point": "Exploratory pre-arrival snapshot; not a verified booking-time forecast."}


def inspect_clustering(algorithm):
    """Read saved clustering comparisons and profiles."""
    files = {
        "kmeans": ["outputs/task1/tables/kmeans_metrics.csv", "outputs/task1/tables/kmeans_optimized_profiles.csv"],
        "dbscan": ["outputs/tables/dbscan_phase2_search.csv", "outputs/tables/dbscan_phase2_tuned_profiles.csv"],
        "agglomerative": ["outputs/task5/tables/task_5_agglomerative_comparison.csv",
                          "outputs/task5/tables/task_5_agglomerative_cluster_profiles.csv"],
    }
    return {a: {f: pd.read_csv(PROJECT_ROOT / f).to_dict(orient="records") for f in fs}
            for a, fs in files.items() if algorithm in (a, "all")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("analyze")
    sub.add_parser("compare")
    sub.add_parser("select-models")
    tuning = sub.add_parser("tuning")
    tuning.add_argument("--name", help="Experiment name, e.g. xgboost_regression_original")
    cluster = sub.add_parser("cluster-view")
    cluster.add_argument("--algorithm", choices=["all", "kmeans", "dbscan", "agglomerative"], default="all")
    schema = sub.add_parser("schema")
    schema.add_argument("--example", action="store_true")
    phase2 = sub.add_parser("phase2")
    phase2.add_argument("action", choices=["develop", "rebuild", "final-test"])
    phase2.add_argument("--suite", choices=["task3", "pca", "all"], default="all")
    demo = sub.add_parser("demo")
    demo.add_argument("--input", type=Path, default=PROJECT_ROOT / "examples/phase2_bookings.json")
    args = parser.parse_args(argv)
    if args.command == "analyze":
        result = analyze()
    elif args.command == "compare":
        result = {"selection": read_json(experiments.ROOT / "deployment.json") if (experiments.ROOT / "deployment.json").exists() else None,
                  "candidates": candidates(), "final_test": read_json(experiments.ROOT / "final_test.json") if (experiments.ROOT / "final_test.json").exists() else None}
    elif args.command == "select-models":
        result = select_models()
    elif args.command == "tuning":
        paths = sorted(experiments.ROOT.glob(f"{args.name or '*'}_search.csv"))
        if not args.name:
            paths += [PROJECT_ROOT / p for p in (
                "outputs/task1/tables/linear_search.csv", "outputs/task1/tables/kmeans_search.csv",
                "outputs/tables/knn_phase2_search.csv", "outputs/tables/knn_phase2_scaled_search.csv",
                "outputs/tables/dbscan_phase2_search.csv", "outputs/task5/tables/task_5_decision_tree_search.csv",
                "outputs/task5/tables/task_5_agglomerative_search.csv") if (PROJECT_ROOT / p).exists()]
        if not paths:
            raise FileNotFoundError("No matching tuning results. Run phase2 develop first.")
        result = {p.name: pd.read_csv(p).replace({np.nan: None}).to_dict(orient="records") for p in paths}
    elif args.command == "cluster-view":
        result = inspect_clustering(args.algorithm)
    elif args.command == "schema":
        from src.inference.task5 import REQUIRED, NUMERIC
        result = (read_json(PROJECT_ROOT / "examples/phase2_bookings.json") if args.example else
                  {"required": REQUIRED, "numeric": NUMERIC, "unknown": "JSON null; use numeric IDs or strings for Agent/Company",
                   "population": "Adults > 0; no Undefined MarketSegment/DistributionChannel"})
    elif args.command == "demo":
        records = read_json(args.input)
        result = {"regression": predict(records), "classification": predict(records, "classification")}
    else:
        if args.action == "develop":
            if args.suite in ("task3", "all"):
                for task in ("regression", "classification"):
                    experiments.develop_one(task)
            if args.suite in ("pca", "all"):
                for representation in ("original", "pca", "lda"):
                    experiments.develop_one("classification", "logistic", representation)
                experiments.develop_one("classification", "xgboost", "pca")
        elif args.action == "rebuild":
            experiments.rebuild()
            if (experiments.ROOT / "deployment.json").exists():
                rebuild_selected()
        else:
            experiments.final_evaluate()
        return
    print(json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


if __name__ == "__main__":
    main()
