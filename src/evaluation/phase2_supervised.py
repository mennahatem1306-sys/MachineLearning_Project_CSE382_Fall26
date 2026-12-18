"""Run XGBoost and PCA/LDA experiments using the shared evaluation setup.

Run: python -m src.evaluation.phase2_supervised develop --suite all
Other actions: rebuild and final-test.
Settings are selected using training CV; test results are recorded separately."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cse382-matplotlib")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, ConfusionMatrixDisplay
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, KFold,
                                     StratifiedKFold, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.classification.decision_tree_phase2 import shared_split
from src.evaluation.task1_protocol import supervised_split, duplicate_overlap
from src.evaluation.xgb_baseline import evaluate
from src.preprocessing.booking import build_preprocessor, load_h2, task_features, TARGETS
from src.utils.config import PROJECT_ROOT, load_config

ROOT = PROJECT_ROOT / "outputs/task3_6"
ARTIFACTS = PROJECT_ROOT / "artifacts/task3_6"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_digest(path):
    """Stable Git text-file identity on Windows (CRLF) and Linux (LF)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def matches_text_digest(path, expected):
    content = Path(path).read_bytes().replace(b"\r\n", b"\n")
    # Older teammate metadata hashes the Windows checkout's bytes.
    return expected in {hashlib.sha256(content).hexdigest(),
                        hashlib.sha256(content.replace(b"\n", b"\r\n")).hexdigest()}


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        from importlib import import_module
        return import_module({"scikit-learn": "sklearn"}.get(name, name)).__version__


def settings():
    return yaml.safe_load((PROJECT_ROOT / "configs/phase2_task3_6.yaml").read_text())


def build_pipeline(task, family="xgboost", representation="original"):
    """Connect preprocessing, an optional PCA/LDA step and the model."""
    if family == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        estimator = (XGBClassifier if task == "classification" else XGBRegressor)(
            random_state=42, n_jobs=settings()["threads"])
    elif family == "logistic" and task == "classification":
        estimator = LogisticRegression(max_iter=3000, random_state=42)
    else:
        raise ValueError("Unsupported supervised family/task")
    steps = [("preprocessing", build_preprocessor(task))]
    if family == "logistic" or representation != "original":
        steps.append(("scaling", StandardScaler()))
    if representation == "pca":
        steps.append(("projection", PCA(n_components=.95, svd_solver="full")))
    elif representation == "lda":
        steps.append(("projection", LinearDiscriminantAnalysis(n_components=1)))
    elif representation != "original":
        raise ValueError("Unknown representation")
    return Pipeline(steps + [("model", estimator)])


def protocol(df, task, config):
    if task == "regression":
        train, val, test, cv, assignments = supervised_split(df, config)
    else:
        train, val, test = shared_split(df, df.IsCanceled, config)
        cv = list(StratifiedKFold(n_splits=config["split"]["cv_folds"], shuffle=True,
                                 random_state=config["random_seed"]).split(df.loc[train], df.loc[train, "IsCanceled"]))
        assignments = pd.DataFrame({"split": "test", "cv_fold": 0}, index=df.index)
        assignments.index.name = "source_row"
        assignments.loc[train, "split"] = "train"
        assignments.loc[val, "split"] = "validation"
        for i, (_, held) in enumerate(cv, 1):
            assignments.loc[train[held], "cv_fold"] = i
    # Match both the rows and order of CV folds used by the existing team models.
    reference = PROJECT_ROOT / f"outputs/xgb_{task}_splits.csv"
    if reference.exists():
        pd.testing.assert_frame_equal(assignments, pd.read_csv(reference, index_col="source_row"), check_dtype=False)
    return train, val, test, cv, assignments


def scores(task, model, X, y):
    result = evaluate(task, model, X, y)
    if task == "classification":
        result["PR_AUC"] = average_precision_score(y, model.predict_proba(X)[:, 1])
    else:
        result["MSE"] = result["RMSE"] ** 2
    return result


def scoring(task):
    return ({"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
            if task == "regression" else {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
                                        "F1": "f1", "ROC_AUC": "roc_auc", "PR_AUC": "average_precision"})


def positive_cv(key, value):
    return -value if key in ("MAE", "RMSE") else value


def develop_one(task, family="xgboost", representation="original"):
    """Compare baseline and tuned models using training CV and validation."""
    ROOT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    name = f"{family}_{task}_{representation}"
    frozen_path = ROOT / f"{name}_frozen.json"
    if frozen_path.exists():
        print(f"{name}: frozen run exists; preserving it. Use rebuild for missing artifacts.", flush=True)
        return json.loads(frozen_path.read_text())
    if (ROOT / "final_test.json").exists():
        raise RuntimeError("Final test recorded. Do not add development experiments to this run.")
    # Load the data, feature policy and shared splits.
    config, cfg = load_config(), settings()
    data_path = PROJECT_ROOT / config["paths"]["raw_data"]
    df, audit = load_h2(data_path)
    train, val, test, cv, assignments = protocol(df, task, config)
    X, y = df[task_features(task)], df[TARGETS[task]]
    assignments.to_csv(ROOT / f"{task}_splits.csv")
    base = build_pipeline(task, family, representation)
    if family == "xgboost" and representation == "pca":
        original = json.loads((ROOT / "xgboost_classification_original_frozen.json").read_text())
        # Hold the original selected estimator constant: isolates the PCA effect.
        base.set_params(**original["variants"][original["selected"]]["parameters"])
    primary = "MAE" if task == "regression" else "F1"
    metric_map = scoring(task)
    print(f"{name}: {len(train)} train, {len(val)} validation, {len(test)} reserved test", flush=True)
    # Compare baseline CV scores with the parameter search.
    with threadpool_limits(limits=cfg["threads"]):
        start = perf_counter()
        baseline_cv = cross_validate(clone(base), X.loc[train], y.loc[train], cv=cv, scoring=metric_map,
                                     n_jobs=1, error_score="raise")
        baseline_cv_seconds = perf_counter() - start
        start = perf_counter()
        baseline = clone(base).fit(X.loc[train], y.loc[train])
        baseline_seconds = perf_counter() - start
        if family == "xgboost" and representation == "original":
            space = cfg["xgboost"]["space"]
            search = RandomizedSearchCV(base, space, n_iter=cfg["xgboost"]["n_iter"], cv=cv,
                                        scoring=metric_map, refit=primary, n_jobs=1, random_state=42,
                                        error_score="raise", verbose=1)
        else:
            space = {}
            if family == "logistic":
                space["model__C"] = cfg["pca"]["logistic_C"]
            if representation == "pca":
                space["projection__n_components"] = cfg["pca"]["variance"]
            search = GridSearchCV(base, space, cv=cv, scoring=metric_map, refit=primary,
                                  n_jobs=1, error_score="raise", verbose=1)
        start = perf_counter()
        search.fit(X.loc[train], y.loc[train])
        search_seconds = perf_counter() - start
    pd.DataFrame(search.cv_results_).to_csv(ROOT / f"{name}_search.csv", index=False)
    # Save validation scores, fold scores and fitted pipelines.
    variants, rows, fold_rows = {}, [], []
    for version, model in (("baseline", baseline), ("tuned", search.best_estimator_)):
        cv_values = {}
        for key in metric_map:
            values = (baseline_cv[f"test_{key}"] if version == "baseline" else
                      np.array([search.cv_results_[f"split{i}_test_{key}"][search.best_index_] for i in range(len(cv))]))
            values = positive_cv(key, values)
            cv_values[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
            for i, value in enumerate(values, 1):
                fold_rows.append({"version": version, "fold": i, "metric": key, "value": value})
        artifact = ARTIFACTS / f"{name}_{version}.joblib"
        joblib.dump(model, artifact)
        val_scores = scores(task, model, X.loc[val], y.loc[val])
        parameters = ({**({k: v for k, v in base.get_params().items() if k.startswith("model__") and
                            k in cfg["xgboost"]["space"]})} if family == "xgboost" else {})
        if version == "tuned":
            parameters.update(search.best_params_)
        # Store effective scalar hyperparameters for deterministic rebuilding.
        if family == "logistic":
            parameters["model__C"] = model.named_steps["model"].C
        if representation == "pca":
            parameters["projection__n_components"] = model.named_steps["projection"].n_components
        info = {"parameters": parameters, "cv": cv_values, "validation": val_scores,
                "artifact_sha256": digest(artifact), "fit_seconds": baseline_seconds if version == "baseline" else search.refit_time_}
        if representation == "pca":
            pca = model.named_steps["projection"]
            info.update(components=int(pca.n_components_), encoded_features=int(pca.n_features_in_),
                        explained_variance=float(pca.explained_variance_ratio_.sum()))
        elif representation == "lda":
            info.update(components=1, encoded_features=int(model.named_steps["projection"].n_features_in_))
        variants[version] = info
        rows += [{"version": version, "evaluation": "validation", **val_scores, "fit_seconds": info["fit_seconds"]},
                 {"version": version, "evaluation": "cv_mean", **{k: v["mean"] for k, v in cv_values.items()}},
                 {"version": version, "evaluation": "cv_std", **{k: v["std"] for k, v in cv_values.items()}}]
        print(f"{name}/{version}: CV {primary}={cv_values[primary]['mean']:.5f}; validation={val_scores[primary]:.5f}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / f"{name}_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(ROOT / f"{name}_cv_folds.csv", index=False)
    # Select by training CV before evaluating the test set.
    b, t = (variants[v]["cv"][primary]["mean"] for v in ("baseline", "tuned"))
    selected = "tuned" if (t < b if task == "regression" else t > b) else "baseline"
    metadata = {"name": name, "task": task, "family": family, "representation": representation,
                "selected": selected, "selection_metric": primary, "selection_scope": "training-only five-fold CV; baseline wins ties",
                "seed": config["random_seed"], "split_config": config["split"], "raw_features": list(X),
                "input_schema": {c: str(X[c].dtype) for c in X}, "data_audit": audit,
                "data_sha256": text_digest(data_path), "splits_sha256": text_digest(ROOT / f"{task}_splits.csv"),
                "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
                "duplicate_overlap": duplicate_overlap(X, train, val, test), "variants": variants,
                "search_space": space, "search_candidates": len(search.cv_results_["params"]),
                "search_seconds": search_seconds, "baseline_cv_seconds": baseline_cv_seconds,
                "threshold": .5, "test_evaluated_during_development": False,
                "previous_test_history": "Other team/legacy scripts have scored this holdout; no claim of a new blind team test.",
                "prediction_point": "Exploratory pre-arrival snapshot; booking-creation feature availability is unverified.",
                "versions": {p: package_version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")}}
    write_json(frozen_path, metadata)
    if task == "classification":
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, version in zip(axes, ("baseline", "tuned")):
            model = baseline if version == "baseline" else search.best_estimator_
            ConfusionMatrixDisplay.from_estimator(model, X.loc[val], y.loc[val], ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(f"{family} {representation}: {version}")
        fig.tight_layout()
        fig.savefig(ROOT / f"{name}_confusion.png", dpi=150)
        plt.close(fig)
    return metadata


def rebuild():
    """Recreate missing fitted pipelines from frozen parameters, without searches/test scoring."""
    config = load_config()
    data_path = PROJECT_ROOT / config["paths"]["raw_data"]
    df, _ = load_h2(data_path)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for path in sorted(ROOT.glob("*_frozen.json")):
        meta = json.loads(path.read_text())
        verify_context(meta, data_path, config)
        train, val, _, _, _ = protocol(df, meta["task"], config)
        for version, info in meta["variants"].items():
            artifact = ARTIFACTS / f"{meta['name']}_{version}.joblib"
            if artifact.exists():
                continue
            model = build_pipeline(meta["task"], meta["family"], meta["representation"]).set_params(**info["parameters"])
            with threadpool_limits(limits=settings()["threads"]):
                model.fit(df.loc[train, meta["raw_features"]], df.loc[train, TARGETS[meta["task"]]])
            measured = scores(meta["task"], model, df.loc[val, meta["raw_features"]], df.loc[val, TARGETS[meta["task"]]])
            if any(not np.isclose(measured[k], v, rtol=1e-5, atol=1e-7) for k, v in info["validation"].items()):
                raise RuntimeError(f"{artifact.name}: rebuilt validation metrics differ. Use recorded library versions.")
            joblib.dump(model, artifact)
            write_json(artifact.with_suffix(".verified.json"), {"sha256": digest(artifact)})
            print(f"Rebuilt {artifact.name}", flush=True)


def verify_context(meta, data_path, config):
    if not matches_text_digest(data_path, meta["data_sha256"]) or config["random_seed"] != meta["seed"] or config["split"] != meta["split_config"]:
        raise ValueError("Data/config differs from frozen experiment")
    if not matches_text_digest(ROOT / f"{meta['task']}_splits.csv", meta["splits_sha256"]):
        raise ValueError("Frozen split assignments changed")


def load_model(meta, version=None):
    version = version or meta["selected"]
    artifact = ARTIFACTS / f"{meta['name']}_{version}.joblib"
    if not artifact.exists():
        raise FileNotFoundError(f"Missing {artifact.name}. Run: python main.py phase2 rebuild")
    accepted = {meta["variants"][version]["artifact_sha256"]}
    verified = artifact.with_suffix(".verified.json")
    if verified.exists():
        accepted.add(json.loads(verified.read_text())["sha256"])
    if digest(artifact) not in accepted:
        raise ValueError(f"{artifact.name} differs from its frozen artifact")
    return joblib.load(artifact)


def final_evaluate(suite="all"):
    destination = ROOT / ("final_task3.json" if suite == "task3" else "final_test.json")
    if destination.exists():
        print(destination.read_text())
        return json.loads(destination.read_text())
    if suite != "task3" and not (ROOT / "deployment.json").exists():
        raise RuntimeError("Freeze application model selection first: python main.py select-models")
    config = load_config()
    data_path = PROJECT_ROOT / config["paths"]["raw_data"]
    df, _ = load_h2(data_path)
    prepared = []
    cached_task3 = json.loads((ROOT / "final_task3.json").read_text())["results"] if suite != "task3" and (ROOT / "final_task3.json").exists() else []
    for path in sorted(ROOT.glob("*_frozen.json")):
        meta = json.loads(path.read_text())
        is_task3 = meta["family"] == "xgboost" and meta["representation"] == "original"
        if suite == "task3" and not is_task3:
            continue
        verify_context(meta, data_path, config)
        if is_task3 and cached_task3:
            continue
        split = pd.read_csv(ROOT / f"{meta['task']}_splits.csv", index_col="source_row")
        test = split.index[split.split.eq("test")]
        for version in meta["variants"]:
            prepared.append((meta, version, test, load_model(meta, version)))
    deployment = json.loads((ROOT / "deployment.json").read_text()) if suite != "task3" else {}
    selected_regression = deployment.get("models", {}).get("regression", {})
    if selected_regression.get("name", "").startswith("knn_"):
        from src.inference.application import load_selected
        meta = json.loads((ROOT / "xgboost_regression_original_frozen.json").read_text())
        meta = {**meta, "name": selected_regression["name"]}
        split = pd.read_csv(ROOT / "regression_splits.csv", index_col="source_row")
        prepared.append((meta, selected_regression["version"], split.index[split.split.eq("test")],
                         load_selected("regression", selected_regression)))
    rows = list(cached_task3)
    with threadpool_limits(limits=settings()["threads"]):
        for meta, version, test, model in prepared:
            rows.append({"name": meta["name"], "version": version, "evaluation": "final_test", "rows": len(test),
                         **scores(meta["task"], model, df.loc[test, meta["raw_features"]], df.loc[test, TARGETS[meta["task"]]])})
    result = {"selection_frozen_before_test": True,
              "deployment_sha256": text_digest(ROOT / "deployment.json") if suite != "task3" else None,
              "caution": "Same holdout used in prior team experiments. Final scores are descriptive, not a new blind test.", "results": rows}
    write_json(destination, result)
    pd.DataFrame(rows).to_csv(ROOT / ("final_task3_metrics.csv" if suite == "task3" else "final_test_metrics.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["develop", "final-test", "rebuild"])
    parser.add_argument("--suite", choices=["task3", "pca", "all"], default="task3")
    args = parser.parse_args()
    if args.action == "final-test":
        final_evaluate(args.suite)
    elif args.action == "rebuild":
        rebuild()
    else:
        if args.suite in ("task3", "all"):
            for task in ("regression", "classification"):
                develop_one(task)
        if args.suite in ("pca", "all"):
            for representation in ("original", "pca", "lda"):
                develop_one("classification", "logistic", representation)
            develop_one("classification", "xgboost", "pca")


if __name__ == "__main__":
    main()
