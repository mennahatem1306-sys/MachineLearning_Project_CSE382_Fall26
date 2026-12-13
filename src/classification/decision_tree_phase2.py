"""Task 5 Phase 2: Decision Tree baseline vs tuned, frozen selection, one-time final test.

    python -m src.classification.decision_tree_phase2               # baseline, search, validation, freeze
    python -m src.classification.decision_tree_phase2 --final-test  # once, after the freeze
    python -m src.classification.decision_tree_phase2 --rebuild-artifacts  # fresh clone: all Task 5 artifacts

Provisional Task 5 protocol (not a team approval): reports/phase2/task5_experimental_protocol.md.
The Phase 1 baseline outputs (outputs/decision_tree_classification_*) are never written here.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cse382-matplotlib"))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, StratifiedKFold, cross_validate, \
    train_test_split

from src.classification.decision_tree import build_pipeline
from src.preprocessing.booking import CATEGORICAL, DROP_REASONS, TARGETS, load_h2, task_features
from src.utils.config import PROJECT_ROOT, load_config, set_seed
from src.utils.task5 import REBUILT, ArtifactsExist, output_dirs, task5_config, write_json as _json

TASK = "classification"
PREFIX = "task_5_decision_tree"
SCORING = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "precision": "precision",
           "recall": "recall", "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
DERIVED_FROM = {"TotalGuests": "Adults + Children + Babies", "IsFamily": "Adults, Children, Babies",
                "hasCompany": "Company", "hasAgent": "Agent", "TotalNights": "StaysInWeekendNights + StaysInWeekNights"}
FROZEN = f"{PREFIX}_frozen_selection.json"
FINAL = f"{PREFIX}_final_test.json"


def shared_split(df, y, config):
    """The exact calls of xgb_baseline.train_baseline for classification: test reserved first, stratified."""
    seed, s = config["random_seed"], config["split"]
    development, test = train_test_split(df.index, test_size=s["test_size"], random_state=seed, stratify=y)
    train, validation = train_test_split(development, test_size=s["val_size"] / (s["train_size"] + s["val_size"]),
                                         random_state=seed, stratify=y.loc[development])
    return train, validation, test


def assignments(index, train, validation):
    split = pd.Series("test", index=index, name="split")
    split.loc[train], split.loc[validation] = "train", "validation"
    return split


def series_sha256(values):
    return hashlib.sha256(pd.util.hash_pandas_object(values, index=True).to_numpy().tobytes()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classification_metrics(y, proba, threshold):
    pred = (proba > threshold).astype(int)  # at 0.5 this equals DecisionTreeClassifier.predict (ties -> 0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def evaluate(pipeline, X, y, threshold):
    proba = pipeline.predict_proba(X)[:, 1]
    return classification_metrics(y, proba, threshold), proba


def feature_importance(pipeline):
    """Impurity importance per encoded column, and summed back to the input column it came from."""
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    rows = []
    for name, value in zip(names, pipeline.named_steps["model"].feature_importances_):
        kind, column = name.split("__", 1)
        source = next(c for c in CATEGORICAL if column.startswith(c + "_")) if kind == "categorical" else column
        rows.append({"encoded_feature": name, "input_column": source, "importance": float(value)})
    encoded = pd.DataFrame(rows).sort_values("importance", ascending=False, ignore_index=True)
    grouped = encoded.groupby("input_column", as_index=False)["importance"].sum()
    grouped["derived_from"] = grouped["input_column"].map(DERIVED_FROM).fillna("raw input")
    return encoded, grouped.sort_values("importance", ascending=False, ignore_index=True)


def duplicate_audit(df, X, y, train, validation, test):
    """Exact duplicates, shared input vectors and label agreement. Test labels are never read."""
    inputs = pd.Series(pd.util.hash_pandas_object(X, index=False).to_numpy(), index=X.index)
    records = pd.Series(pd.util.hash_pandas_object(df, index=False).to_numpy(), index=df.index)
    no_label = pd.Series(pd.util.hash_pandas_object(df.drop(columns=TARGETS[TASK]), index=False).to_numpy(),
                         index=df.index)
    groups = pd.DataFrame({"inputs": inputs, "record": records}).groupby("inputs")["record"].nunique()
    train_inputs, train_records, train_no_label = set(inputs[train]), set(records[train]), set(no_label[train])
    matched = inputs[validation].isin(train_inputs)
    majority = y[train].groupby(inputs[train]).mean()
    agree = (majority.loc[inputs[validation][matched].to_numpy()].to_numpy() >= 0.5).astype(int) == \
        y[validation][matched].to_numpy()
    labels_per_input = y[train].groupby(inputs[train]).nunique()
    return {
        "eligible_rows": len(df),
        "exact_duplicate_source_rows": int(df.duplicated().sum()),
        "distinct_input_vectors": int(inputs.nunique()),
        "rows_sharing_input_vector": int(inputs.duplicated(keep=False).sum()),
        "input_groups_with_different_records": int((groups > 1).sum()),
        "validation": {
            "rows": len(validation),
            "exact_record_in_train": int(records[validation].isin(train_records).sum()),
            "input_vector_in_train": int(matched.sum()),
            "input_vector_in_train_share": float(matched.mean()),
            "label_equals_train_majority_share": float(agree.mean()) if len(agree) else None,
            "cancel_rate_matched": float(y[validation][matched].mean()) if matched.any() else None,
            "cancel_rate_unmatched": float(y[validation][~matched].mean()) if (~matched).any() else None,
        },
        "test": {
            "rows": len(test),
            "record_except_label_in_train": int(no_label[test].isin(train_no_label).sum()),
            "input_vector_in_train": int(inputs[test].isin(train_inputs).sum()),
            "input_vector_in_train_share": float(inputs[test].isin(train_inputs).mean()),
            "note": "Counts only; test labels are not read before the final test.",
        },
        "train_input_vectors_with_both_labels": int((labels_per_input > 1).sum()),
        "train_distinct_input_vectors": int(len(labels_per_input)),
        "interpretation": "Shared input vectors make validation optimistic for memorising models. This is not "
                          "evidence of target leakage: the inputs exclude outcome fields.",
    }


def group_sensitivity(X, y, train, validation, best_params, config, threshold):
    """Sensitivity only: regroup the official development rows so identical inputs never straddle the split."""
    development = train.append(validation)
    groups = pd.util.hash_pandas_object(X.loc[development], index=False).to_numpy()
    s = config["split"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=s["val_size"] / (s["train_size"] + s["val_size"]),
                                 random_state=config["random_seed"])
    fit_pos, held_pos = next(splitter.split(X.loc[development], y.loc[development], groups))
    fit_rows, held_rows = development[fit_pos], development[held_pos]
    assert not set(groups[fit_pos]) & set(groups[held_pos])
    rows = []
    for name, params in (("baseline", {}), ("tuned", best_params)):
        pipeline = build_pipeline().set_params(**params).fit(X.loc[fit_rows], y.loc[fit_rows])
        metrics, _ = evaluate(pipeline, X.loc[held_rows], y.loc[held_rows], threshold)
        rows.append({"model": name, "evaluation": "group-aware held-out development rows",
                     "fit_rows": len(fit_rows), "evaluated_rows": len(held_rows), **metrics})
    return pd.DataFrame(rows)


def check_committed_split(split):
    path = PROJECT_ROOT / "outputs/xgb_classification_splits.csv"
    if not path.exists():
        return None
    committed = pd.read_csv(path, index_col="source_row")["split"]
    if not committed.index.equals(split.index) or not committed.equals(split.rename("split")):
        raise RuntimeError("Shared classification split differs from outputs/xgb_classification_splits.csv")
    return True


def _summary(cv, prefix="test_"):
    return {m: {"mean": float(np.mean(cv[prefix + m])), "std": float(np.std(cv[prefix + m], ddof=1))} for m in SCORING}


def develop(df=None, root=None, t5=None, n_jobs=-1):
    config, t5 = load_config(), t5 or task5_config()
    dt, seed = t5["decision_tree"], config["random_seed"]
    set_seed(seed)
    dirs = output_dirs(root)
    if (dirs["tables"] / FINAL).exists():
        raise RuntimeError(f"{FINAL} exists: the final test was already run. Develop into a different root.")
    data_path, real = PROJECT_ROOT / config["paths"]["raw_data"], df is None
    df, audit = load_h2(data_path) if real else (df, {"retained_rows": len(df)})
    X, y = df[task_features(TASK)], df[TARGETS[TASK]].astype(int)
    train, validation, test = shared_split(df, y, config)
    split = assignments(df.index, train, validation)
    matches_committed = check_committed_split(split) if real else None  # raises before any fitting
    folds = StratifiedKFold(n_splits=config["split"]["cv_folds"], shuffle=True, random_state=seed)
    X_train, y_train, X_val, y_val = X.loc[train], y.loc[train], X.loc[validation], y.loc[validation]
    threshold = dt["threshold"]
    print(f"Task 5 Decision Tree: train={len(train):,} validation={len(validation):,} test={len(test):,} "
          "(test not used)", flush=True)

    baseline = build_pipeline()
    started = perf_counter()
    baseline_cv = cross_validate(clone(baseline), X_train, y_train, cv=folds, scoring=SCORING, n_jobs=n_jobs)
    baseline_cv_seconds = perf_counter() - started
    started = perf_counter()
    baseline.fit(X_train, y_train)
    baseline_fit_seconds = perf_counter() - started

    space = {f"model__{k}": v for k, v in dt["search"]["space"].items()}
    search = RandomizedSearchCV(build_pipeline(), space, n_iter=dt["search"]["n_iter"], scoring=SCORING,
                                refit=dt["scoring"], cv=folds, random_state=seed, n_jobs=n_jobs)
    started = perf_counter()
    search.fit(X_train, y_train)
    search_seconds = perf_counter() - started
    tuned, best = search.best_estimator_, search.best_index_
    print(f"Search: {len(search.cv_results_['params'])} configurations in {search_seconds:.1f}s; "
          f"best CV {dt['scoring']} {search.best_score_:.4f}", flush=True)

    base_val, base_proba = evaluate(baseline, X_val, y_val, threshold)
    tuned_val, tuned_proba = evaluate(tuned, X_val, y_val, threshold)
    selected = "tuned" if tuned_val[dt["scoring"]] > base_val[dt["scoring"]] else "baseline"  # tie keeps baseline
    cvr = search.cv_results_
    tuned_cv = {m: {"mean": float(cvr[f"mean_test_{m}"][best]),
                    "std": float(np.std([cvr[f"split{i}_test_{m}"][best] for i in range(folds.n_splits)], ddof=1))}
                for m in SCORING}

    # Tables
    def metric_table(cv, val):
        return pd.DataFrame({"cv_mean": {m: cv[m]["mean"] for m in SCORING}, "cv_std": {m: cv[m]["std"] for m in SCORING},
                             "validation": {m: val[m] for m in SCORING}}).rename_axis("metric")
    metric_table(_summary(baseline_cv), base_val).to_csv(dirs["tables"] / f"{PREFIX}_baseline_metrics.csv")
    metric_table(tuned_cv, tuned_val).to_csv(dirs["tables"] / f"{PREFIX}_tuned_metrics.csv")
    folds_rows = [{"model": "baseline", "fold": i + 1, **{m: baseline_cv[f"test_{m}"][i] for m in SCORING}}
                  for i in range(folds.n_splits)]
    folds_rows += [{"model": "tuned", "fold": i + 1, **{m: cvr[f"split{i}_test_{m}"][best] for m in SCORING}}
                   for i in range(folds.n_splits)]
    pd.DataFrame(folds_rows).to_csv(dirs["tables"] / f"{PREFIX}_cv_results.csv", index=False)
    keep = [c for c in cvr if c.startswith(("param_", "mean_", "std_", "rank_"))]
    pd.DataFrame(cvr)[keep].sort_values(f"rank_test_{dt['scoring']}").to_csv(
        dirs["tables"] / f"{PREFIX}_search.csv", index=False)
    encoded, grouped = feature_importance(tuned)
    encoded.to_csv(dirs["tables"] / f"{PREFIX}_feature_importance_encoded.csv", index=False)
    grouped.to_csv(dirs["tables"] / f"{PREFIX}_feature_importance.csv", index=False)
    duplicates = duplicate_audit(df, X, y, train, validation, test)
    _json(duplicates, dirs["tables"] / "task_5_duplicate_audit.json")
    sensitivity = group_sensitivity(X, y, train, validation, search.best_params_, config, threshold)
    official = pd.DataFrame([{"model": n, "evaluation": "official validation", "fit_rows": len(train),
                              "evaluated_rows": len(validation), **v} for n, v in (("baseline", base_val),
                                                                                   ("tuned", tuned_val))])
    pd.concat([official, sensitivity], ignore_index=True).to_csv(
        dirs["tables"] / f"{PREFIX}_group_sensitivity.csv", index=False)

    # Artifacts and freeze
    hashes = {}
    for name, pipeline in (("baseline", baseline), ("tuned", tuned)):
        path = dirs["artifacts"] / f"{PREFIX}_{name}.joblib"
        joblib.dump(pipeline, path)
        hashes[name] = file_sha256(path)
    split_hash = series_sha256(split)
    frozen = {"selected": selected, "rule": f"higher validation {dt['scoring']} (a tie keeps the baseline)",
              "threshold": threshold, "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "validation": {"baseline": base_val[dt["scoring"]], "tuned": tuned_val[dt["scoring"]]},
              "pipeline_sha256": hashes, "split_sha256": split_hash,
              "data_sha256": file_sha256(data_path) if real else None, "test_evaluated": False}
    _json(frozen, dirs["tables"] / FROZEN)
    tree = lambda p: {"depth": int(p.named_steps["model"].get_depth()), "leaves": int(p.named_steps["model"].get_n_leaves())}  # noqa: E731
    _json({
        "protocol": "Provisional Task 5 protocol (reports/phase2/task5_experimental_protocol.md); not a team approval",
        "target": TARGETS[TASK], "positive_class": 1, "seed": seed, "split_config": config["split"],
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "split_sha256": split_hash, "matches_committed_xgb_classification_split": matches_committed,
        "cv": f"{folds.n_splits}-fold StratifiedKFold on the training split only (shuffle, seed {seed})",
        "data_audit": audit, "raw_features": task_features(TASK), "dropped_columns": DROP_REASONS[TASK],
        "encoded_feature_count": int(len(encoded)),
        "baseline": {"model_parameters": baseline.named_steps["model"].get_params(), "cv": _summary(baseline_cv),
                     "validation": base_val, "cv_seconds": baseline_cv_seconds, "fit_seconds": baseline_fit_seconds,
                     "tree": tree(baseline)},
        "tuned": {"search": "RandomizedSearchCV", "n_iter": dt["search"]["n_iter"], "scoring": dt["scoring"],
                  "search_space": dt["search"]["space"], "best_params": {k.removeprefix("model__"): v for k, v
                                                                          in search.best_params_.items()},
                  "cv": tuned_cv, "validation": tuned_val, "search_seconds": search_seconds,
                  "refit_seconds": float(search.refit_time_), "tree": tree(tuned)},
        "selected": selected, "threshold": threshold, "test_evaluated": False,
        "artifacts": {name: f"artifacts/task5/{PREFIX}_{name}.joblib" for name in hashes},
        "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "joblib"]},
    }, dirs["tables"] / f"{PREFIX}_metadata.json")

    _plot_confusion({"Baseline": base_val, "Tuned": tuned_val}, "validation",
                    dirs["figures"] / f"{PREFIX}_confusion_matrices.png")
    _plot_roc_pr(y_val, {"Baseline": base_proba, "Tuned": tuned_proba}, dirs["figures"] / f"{PREFIX}_roc_pr.png")
    _plot_importance(grouped.head(dt["top_features"]), dirs["figures"] / f"{PREFIX}_feature_importance.png")
    _plot_comparison(base_val, tuned_val, dirs["figures"] / f"{PREFIX}_comparison.png")
    _plot_search(pd.DataFrame(cvr), dt["scoring"], dirs["figures"] / f"{PREFIX}_search.png")
    print(f"Frozen selection: {selected} (validation {dt['scoring']}: baseline {base_val[dt['scoring']]:.4f}, "
          f"tuned {tuned_val[dt['scoring']]:.4f}). Final test not run.", flush=True)
    return {"baseline": base_val, "tuned": tuned_val, "selected": selected, "best_params": search.best_params_}


def final_test(df=None, root=None):
    """Score both frozen pipelines on the reserved test rows once; later calls return the saved ledger."""
    dirs = output_dirs(root)
    ledger = dirs["tables"] / FINAL
    if ledger.exists():
        return json.loads(ledger.read_text(encoding="utf-8"))
    frozen_path = dirs["tables"] / FROZEN
    if not frozen_path.exists():
        raise RuntimeError(f"{FROZEN} not found: run development and freeze the selection first.")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    config = load_config()
    data_path, real = PROJECT_ROOT / config["paths"]["raw_data"], df is None
    if real:
        if file_sha256(data_path) != frozen["data_sha256"]:
            raise RuntimeError("Data file changed since the freeze.")
        df, _ = load_h2(data_path)
    X, y = df[task_features(TASK)], df[TARGETS[TASK]].astype(int)
    train, validation, test = shared_split(df, y, config)
    if series_sha256(assignments(df.index, train, validation)) != frozen["split_sha256"]:
        raise RuntimeError("Split assignments changed since the freeze.")
    results = {}
    for name, digest in frozen["pipeline_sha256"].items():
        path = dirs["artifacts"] / f"{PREFIX}_{name}.joblib"
        if file_sha256(path) != digest:
            raise RuntimeError(f"{path.name} changed since the freeze.")
        results[name], _ = evaluate(joblib.load(path), X.loc[test], y.loc[test], frozen["threshold"])
    record = {"selected_before_test": frozen["selected"], "frozen_at_utc": frozen["frozen_at_utc"],
              "tested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "test_rows": len(test),
              "threshold": frozen["threshold"], "metrics": results,
              "note": "Scored once after the freeze; no setting was changed using these scores."}
    _json(record, ledger)
    pd.DataFrame(results).T.rename_axis("model").to_csv(dirs["tables"] / f"{PREFIX}_final_test_metrics.csv")
    _plot_confusion({"Baseline": results["baseline"], "Tuned": results["tuned"]}, "final test",
                    dirs["figures"] / f"{PREFIX}_test_confusion_matrices.png")
    return record


def rebuild_artifacts(df=None, root=None):
    """Fresh clone only: refit the two frozen configurations on the training split, because fitted pipelines are
    not in Git. No search, selection or test scoring. Existing files are never replaced, and nothing is saved
    unless the recorded validation metrics are reproduced."""
    dirs = output_dirs(root)
    paths = {name: dirs["artifacts"] / f"{PREFIX}_{name}.joblib" for name in ("baseline", "tuned")}
    if any(path.exists() for path in paths.values()):
        raise ArtifactsExist(f"Decision Tree pipelines already exist in {dirs['artifacts']}; nothing was rebuilt. "
                             "Move them elsewhere first to rebuild them.")
    meta_path = dirs["tables"] / f"{PREFIX}_metadata.json"
    if not meta_path.exists():
        raise RuntimeError(f"{meta_path.name} not found: run development first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    config, real = load_config(), df is None
    if real:
        df, _ = load_h2(PROJECT_ROOT / config["paths"]["raw_data"])
    X, y = df[task_features(TASK)], df[TARGETS[TASK]].astype(int)
    train, validation, _ = shared_split(df, y, config)
    if real:
        check_committed_split(assignments(df.index, train, validation))
    fitted = {}
    for name in paths:
        params = {**meta["baseline"]["model_parameters"], **(meta["tuned"]["best_params"] if name == "tuned" else {})}
        fitted[name] = build_pipeline().set_params(**{f"model__{k}": v for k, v in params.items()}).fit(
            X.loc[train], y.loc[train])
        metrics, _ = evaluate(fitted[name], X.loc[validation], y.loc[validation], meta["threshold"])
        wrong = [m for m, v in metrics.items() if not np.isclose(v, meta[name]["validation"][m], rtol=0, atol=1e-9)]
        if wrong:
            raise RuntimeError(f"Rebuilt {name} does not reproduce the recorded validation {wrong}; nothing saved. "
                               f"Recorded with {meta['versions']}.")
    for name, path in paths.items():
        joblib.dump(fitted[name], path)
    _json({"pipeline_sha256": {name: file_sha256(path) for name, path in paths.items()},
           "note": "Refit of the frozen configurations; recorded validation metrics reproduced. Not a new selection."},
          dirs["artifacts"] / REBUILT)
    return paths


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_confusion(scores, label, path):
    fig, axes = plt.subplots(1, len(scores), figsize=(5 * len(scores), 4.3))
    for ax, (name, s) in zip(np.atleast_1d(axes), scores.items()):
        matrix = np.array([[s["TN"], s["FP"]], [s["FN"], s["TP"]]])
        ConfusionMatrixDisplay(matrix, display_labels=["Not canceled", "Canceled"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(f"{name} ({label})")
    _save(fig, path)


def _plot_roc_pr(y, probas, path):
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, proba in probas.items():
        RocCurveDisplay.from_predictions(y, proba, name=name, ax=roc)
        PrecisionRecallDisplay.from_predictions(y, proba, name=name, ax=pr)
    roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    pr.axhline(float(np.mean(y)), color="k", ls="--", lw=0.8, label="Prevalence")
    pr.legend(loc="lower left")
    roc.set_title("ROC (validation)")
    pr.set_title("Precision-recall (validation)")
    _save(fig, path)


def _plot_importance(grouped, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(grouped["input_column"][::-1], grouped["importance"][::-1], color="#3b6ea5")
    ax.set_xlabel("Impurity importance, summed over one-hot columns (tuned tree)")
    ax.set_title("Feature importance (tuned tree)\nassociation with the model's splits, not causation", fontsize=11)
    _save(fig, path)


def _plot_comparison(base, tuned, path):
    names = list(SCORING)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for offset, (label, scores, color) in enumerate((("Baseline", base, "#999999"), ("Tuned", tuned, "#3b6ea5"))):
        bars = ax.bar(x + (offset - 0.5) * 0.38, [scores[n] for n in names], 0.38, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Decision Tree: baseline vs tuned (validation)")
    ax.legend()
    _save(fig, path)


def _as_label(values):
    """None/NaN -> 'None'; whole floats (from a CSV) -> '15'; works for in-memory and re-read search tables."""
    return values.astype(object).map(lambda v: "None" if pd.isna(v) else
                                     str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))


def _plot_search(cvr, scoring, path):
    depth = _as_label(cvr["param_model__max_depth"])
    order = sorted(depth.unique(), key=lambda d: (d == "None", float(d) if d != "None" else 0))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for weight, color in (("None", "#999999"), ("balanced", "#3b6ea5")):
        mask = _as_label(cvr["param_model__class_weight"]).eq(weight)
        ax.scatter([order.index(d) for d in depth[mask]], cvr.loc[mask, f"mean_test_{scoring}"], color=color,
                   label=f"class_weight={weight}", alpha=0.8)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlabel("max_depth")
    ax.set_ylabel(f"mean 5-fold CV {scoring}")
    ax.set_title("Randomized search: CV score of each sampled configuration")
    ax.legend()
    _save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final-test", action="store_true", help="score the frozen pipelines on the test split once")
    parser.add_argument("--rebuild-artifacts", action="store_true",
                        help="fresh clone: restore every missing Task 5 artifact from the frozen settings")
    args = parser.parse_args()
    if args.final_test:
        print(json.dumps(final_test(), indent=2))
    elif args.rebuild_artifacts:
        from src.clustering import agglomerative_phase2
        for rebuild in (rebuild_artifacts, agglomerative_phase2.rebuild_artifacts):
            try:
                print("Rebuilt and verified:", *(str(path) for path in rebuild().values()), sep="\n  ")
            except ArtifactsExist as kept:
                print(f"Kept: {kept}")
    else:
        develop()
