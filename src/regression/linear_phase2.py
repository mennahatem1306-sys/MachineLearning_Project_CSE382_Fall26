"""Train, tune and evaluate Linear Regression for ADR."""

import argparse
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.preprocessing.booking import build_preprocessor, task_features
from src.evaluation.task1_protocol import (
    context, directories, task1_config, save_json, read_json, sha256,
    supervised_split, duplicate_overlap, provenance,
)


def build_pipeline():
    """Combine booking preparation, numeric scaling and Linear Regression."""
    preprocessing = build_preprocessor("regression")
    columns = preprocessing.named_steps["columns"]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    columns.set_params(
        numeric=numeric,
        sparse_threshold=1.0,
        categorical__encode__sparse_output=True,
    )
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", LinearRegression()),
    ])


def scores(y, prediction):
    """Calculate the regression error metrics."""
    mse = float(mean_squared_error(y, prediction))
    return {"MAE": float(mean_absolute_error(y, prediction)), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(y, prediction))}


def develop():
    """Train, tune and save results without scoring the test set."""
    paths = directories()
    if (paths["tables"] / "linear_final_test.json").exists():
        raise RuntimeError("Final evaluation already exists. Use main.py task1 --run-dir outputs/task1_reproduction for a separate reproduction; do not retune against the scored holdout.")
    # Load data and use the shared regression splits.
    config, df, audit, data_path = context()
    train, val, test, cv, assignments = supervised_split(df, config)
    X, y = df[task_features("regression")], df.ADR
    if not np.isfinite(y.loc[train]).all():
        raise ValueError("Nonfinite training ADR requires investigation.")
    assignments.to_csv(paths["tables"] / "linear_splits.csv")
    baseline = build_pipeline()
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "R2": "r2",
    }
    print(f"Linear Regression: {len(train):,} train / {len(val):,} validation / {len(test):,} reserved test", flush=True)
    # Evaluate the baseline, then search the configured parameters.
    with threadpool_limits(limits=4):
        base_cv = cross_validate(
            baseline, X.loc[train], y.loc[train], cv=cv, scoring=scoring
        )
        started = perf_counter()
        baseline.fit(X.loc[train], y.loc[train])
        base_fit = perf_counter() - started
        search = GridSearchCV(
            build_pipeline(),
            task1_config()["regression"]["search"],
            cv=cv,
            scoring=scoring,
            refit="MAE",
            n_jobs=1,
            return_train_score=False,
        )
        started = perf_counter()
        search.fit(X.loc[train], y.loc[train])
        search_time = perf_counter() - started
        tuned = search.best_estimator_
        # Compare validation scores and save both pipelines.
        result_rows = []
        for version, model, fit_seconds in [("baseline", baseline, base_fit),
                                             ("tuned", tuned, search.refit_time_)]:
            prediction = model.predict(X.loc[val])
            result_rows.append({"version": version, "evaluation": "validation",
                                **scores(y.loc[val], prediction), "fit_seconds": fit_seconds})
            pd.DataFrame({"source_row": val, "actual_ADR": y.loc[val].to_numpy(),
                          "predicted_ADR": prediction}).to_csv(paths["tables"] / f"linear_{version}_validation_predictions.csv", index=False)
            joblib.dump(model, paths["artifacts"] / f"linear_{version}.joblib", compress=3)

    # Save fold scores and their mean and standard deviation.
    cv_rows = []
    best = search.best_index_
    for fold in range(config["split"]["cv_folds"]):
        for version in ("baseline", "tuned"):
            metrics = ({key: base_cv[f"test_{key}"][fold] for key in scoring} if version == "baseline" else
                       {key: search.cv_results_[f"split{fold}_test_{key}"][best] for key in scoring})
            cv_rows.append({"version": version, "fold": fold + 1, "MAE": -metrics["MAE"],
                            "MSE": -metrics["MSE"], "RMSE": np.sqrt(-metrics["MSE"]), "R2": metrics["R2"]})
    folds = pd.DataFrame(cv_rows)
    folds.to_csv(paths["tables"] / "linear_cv_folds.csv", index=False)
    for version in ("baseline", "tuned"):
        subset = folds.loc[folds.version.eq(version)]
        result_rows.append({"version": version, "evaluation": "training_cv_mean",
                            **subset[["MAE", "MSE", "RMSE", "R2"]].mean().to_dict(), "fit_seconds": None})
        result_rows.append({"version": version, "evaluation": "training_cv_std",
                            **subset[["MAE", "MSE", "RMSE", "R2"]].std(ddof=1).to_dict(), "fit_seconds": None})
    results = pd.DataFrame(result_rows)
    results.to_csv(paths["tables"] / "linear_metrics.csv", index=False)
    pd.DataFrame(search.cv_results_).to_csv(paths["tables"] / "linear_search.csv", index=False)
    features = baseline.named_steps["preprocessing"].get_feature_names_out()
    pd.Series(features, name="encoded_feature").to_csv(paths["tables"] / "linear_baseline_features.csv", index=False)
    base_cv_mae = float(-base_cv["test_MAE"].mean())
    tuned_cv_mae = float(-search.best_score_)
    selected = "tuned" if tuned_cv_mae < base_cv_mae else "baseline"
    # Record the selected settings before final test evaluation.
    metadata = {
        **provenance(config, audit, data_path), "raw_features": task_features("regression"),
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "raw_predictor_overlap": duplicate_overlap(X, train, val, test),
        "search_space": task1_config()["regression"]["search"], "best_parameters": search.best_params_,
        "selection_metric": "Lowest mean training-only 5-fold CV MAE; baseline wins ties",
        "best_cv_MAE": tuned_cv_mae, "baseline_cv_MAE": base_cv_mae,
        "search_seconds": search_time, "n_candidates": len(search.cv_results_["params"]),
        "selected_version": selected, "test_evaluated": False,
        "frozen_artifact_sha256": {v: sha256(paths["artifacts"] / f"linear_{v}.joblib") for v in ("baseline", "tuned")},
        "splits_sha256": sha256(paths["tables"] / "linear_splits.csv"),
        "input_schema": {c: str(X[c].dtype) for c in X},
    }
    save_json(paths["tables"] / "linear_frozen_selection.json", metadata)
    plot_validation(paths, result_rows[:2])
    print(results.to_string(index=False), flush=True)
    print("Frozen model selection saved. Test data not predicted or scored.", flush=True)
    return metadata


def plot_validation(paths, rows):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for ax, version in zip(axes[:2], ("baseline", "tuned")):
        p = pd.read_csv(paths["tables"] / f"linear_{version}_validation_predictions.csv")
        ax.hexbin(p.actual_ADR, p.predicted_ADR, gridsize=50, bins="log", mincnt=1, cmap="Blues")
        lo = min(p.actual_ADR.min(), p.predicted_ADR.min())
        hi = max(p.actual_ADR.max(), p.predicted_ADR.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#be5137")
        ax.set(title=f"{version.title()} | full ADR range", xlabel="Actual ADR", ylabel="Predicted ADR")
    positions = np.arange(2)
    for offset, metric, color in [(-.18, "MAE", "#237c91"), (.18, "RMSE", "#d99837")]:
        bars = axes[2].bar(positions + offset, [r[metric] for r in rows], .34, label=metric, color=color)
        axes[2].bar_label(bars, fmt="%.2f", padding=3)
    axes[2].set_xticks(positions, ["Baseline", "Tuned"])
    axes[2].set(title="Validation error | lower is better", ylabel="ADR units")
    axes[2].legend()
    fig.suptitle("Linear Regression | saved validation predictions")
    fig.savefig(paths["figures"] / "linear_validation.png", dpi=170)
    plt.close(fig)


def final_evaluate():
    """One explicit final holdout pass after the development selection is frozen."""
    paths = directories()
    destination = paths["tables"] / "linear_final_test.json"
    if destination.exists():
        print("Final evaluation already recorded; returning saved results, not rescoring.")
        print(pd.DataFrame(read_json(destination)["results"]).to_string(index=False))
        return read_json(destination)
    frozen = read_json(paths["tables"] / "linear_frozen_selection.json")
    config, df, _, data_path = context()
    if sha256(data_path) != frozen["data_sha256"] or config["split"] != frozen["split_config"] or config["random_seed"] != frozen["seed"]:
        raise ValueError("Data or split settings changed since selection was frozen.")
    if sha256(paths["tables"] / "linear_splits.csv") != frozen["splits_sha256"]:
        raise ValueError("Frozen split assignments changed.")
    # Verify both artifacts before inspecting any test target.
    for version in ("baseline", "tuned"):
        if sha256(paths["artifacts"] / f"linear_{version}.joblib") != frozen["frozen_artifact_sha256"][version]:
            raise ValueError("Frozen prediction artifact changed.")
    assignments = pd.read_csv(paths["tables"] / "linear_splits.csv")
    ids = assignments.loc[assignments.split.eq("test"), "source_row"]
    X, y = df.loc[ids, frozen["raw_features"]], df.loc[ids, "ADR"]
    rows = []
    with threadpool_limits(limits=4):
        for version in ("baseline", "tuned"):
            model = joblib.load(paths["artifacts"] / f"linear_{version}.joblib")
            rows.append({"version": version, "evaluation": "final_test", **scores(y, model.predict(X))})
    result = {"model_choice_frozen_before_evaluation": frozen["selected_version"],
              "results": rows, "test_rows": len(ids), "data_sha256": frozen["data_sha256"],
              "prior_test_history": frozen["previous_test_use"]}
    save_json(destination, result)
    pd.DataFrame(rows).to_csv(paths["tables"] / "linear_final_test_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-evaluate", action="store_true", help="Score frozen artifacts once; do not tune afterward")
    args = parser.parse_args()
    final_evaluate() if args.final_evaluate else develop()


if __name__ == "__main__":
    main()
