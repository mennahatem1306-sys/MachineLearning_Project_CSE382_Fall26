"""Task 4: Logistic Regression + LDA for IsCanceled (owner: Fadi Adel Albert, 23P0198).

Baseline vs tuned Logistic Regression on three feature representations that share
the team's classification rows, stratified 70/15/15 split and five training CV folds:

    original  preprocessing -> StandardScaler -> LogisticRegression
    pca       preprocessing -> StandardScaler -> PCA                       -> LogisticRegression
    lda       preprocessing -> StandardScaler -> LinearDiscriminantAnalysis -> LogisticRegression

Every learned step (imputation, encoding, scaling, PCA, LDA, the classifier) sits
inside one Pipeline, so it is refitted on the training part of every CV fold and
never sees validation or test rows. Selection = highest mean training-CV F1.

    python -m src.classification.logistic_phase2 develop        # baseline + grid search, validation only
    python -m src.classification.logistic_phase2 final-test     # once, after choices are frozen
    python -m src.classification.logistic_phase2 rebuild        # re-create missing .joblib files, no search
    python -m src.classification.logistic_phase2 predict --input examples/phase2_bookings.json
"""

import argparse
import json
import os
import warnings
from itertools import product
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation.phase2_supervised import (digest, package_version, protocol, scores, scoring,
                                              text_digest, write_json)
from src.evaluation.task1_protocol import duplicate_overlap
from src.preprocessing.booking import build_preprocessor, load_h2, task_features, TARGETS
from src.utils.config import PROJECT_ROOT, load_config

TASK = "classification"
REPRESENTATIONS = ("original", "pca", "lda")
ROOT = PROJECT_ROOT / "outputs/task4"
ARTIFACTS = PROJECT_ROOT / "artifacts/task4"
ASSETS = PROJECT_ROOT / "reports/phase2/assets"
PRIMARY = "F1"


def settings():
    return yaml.safe_load((PROJECT_ROOT / "configs/phase2_task4.yaml").read_text())


def build_pipeline(representation="original", cfg=None):
    """Untuned (baseline) pipeline; the grid search changes only named parameters."""
    cfg = cfg or settings()
    base = cfg["baseline"]
    # Baseline = scikit-learn defaults (lbfgs, C=1, L2). The grid switches to liblinear,
    # which supports both L1 and L2 penalties.
    model = LogisticRegression(C=base["C"], max_iter=cfg["max_iter"], random_state=42)
    steps = [("preprocessing", build_preprocessor(TASK)), ("scaling", StandardScaler())]
    if representation == "pca":
        steps.append(("projection", PCA(n_components=base["pca_variance"], svd_solver="full")))
    elif representation == "lda":
        # Binary target: LDA can keep at most classes - 1 = 1 discriminant direction.
        steps.append(("projection", LinearDiscriminantAnalysis(n_components=1, solver=base["lda_solver"])))
    elif representation != "original":
        raise ValueError(f"Unknown representation {representation!r}")
    return Pipeline(steps + [("model", model)])


def search_space(representation, cfg=None):
    cfg = cfg or settings()
    grid = dict(cfg["logistic_grid"])
    if representation == "pca":
        return {**grid, **cfg["pca_grid"]}
    if representation == "lda":
        return [{**grid, **extra} for extra in cfg["lda_grid"]]
    return grid


def candidate_count(space):
    spaces = space if isinstance(space, list) else [space]
    return sum(int(np.prod([len(v) for v in s.values()])) for s in spaces)


def load_data():
    config = load_config()
    data_path = PROJECT_ROOT / config["paths"]["raw_data"]
    df, audit = load_h2(data_path)
    train, val, test, cv, assignments = protocol(df, TASK, config)
    X, y = df[task_features(TASK)], df[TARGETS[TASK]]
    return config, data_path, df, audit, train, val, test, cv, assignments, X, y


def projection_info(model):
    if "projection" not in model.named_steps:
        n = model.named_steps["model"].n_features_in_
        return {"components": int(n), "encoded_features": int(n)}
    projection = model.named_steps["projection"]
    info = {"encoded_features": int(projection.n_features_in_)}
    if isinstance(projection, PCA):
        info.update(components=int(projection.n_components_),
                    explained_variance=float(projection.explained_variance_ratio_.sum()))
    else:
        info.update(components=1, lda_solver=projection.solver)
        if projection.solver == "svd":
            info["explained_variance"] = float(projection.explained_variance_ratio_.sum())
    return info


def model_parameters(model):
    keep = ("model__solver", "model__C", "model__l1_ratio", "model__class_weight", "projection__n_components",
            "projection__solver", "projection__shrinkage")
    return {k: v for k, v in model.get_params().items() if k in keep}


def develop_one(representation, data, cfg):
    name = f"logistic_{representation}"
    frozen_path = ROOT / f"{name}_frozen.json"
    if frozen_path.exists():
        print(f"{name}: frozen run exists; preserving it (use rebuild for missing artifacts).", flush=True)
        return json.loads(frozen_path.read_text())
    if (ROOT / "final_test.json").exists():
        raise RuntimeError("Task 4 final test already recorded; do not add development experiments.")
    config, data_path, df, audit, train, val, test, cv, assignments, X, y = data
    base = build_pipeline(representation, cfg)
    space = search_space(representation, cfg)
    metric_map = scoring(TASK)
    print(f"{name}: {len(train)} train / {len(val)} validation / {len(test)} test (test untouched); "
          f"{candidate_count(space)} candidates x {len(cv)} folds", flush=True)
    with threadpool_limits(limits=cfg["threads"]), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        start = perf_counter()
        baseline_cv = cross_validate(clone(base), X.loc[train], y.loc[train], cv=cv, scoring=metric_map,
                                     n_jobs=cfg["n_jobs"], error_score="raise")
        baseline_cv_seconds = perf_counter() - start
        start = perf_counter()
        baseline = clone(base).fit(X.loc[train], y.loc[train])
        baseline_seconds = perf_counter() - start
        search = GridSearchCV(base, space, cv=cv, scoring=metric_map, refit=PRIMARY,
                              n_jobs=cfg["n_jobs"], error_score="raise", verbose=1)
        start = perf_counter()
        search.fit(X.loc[train], y.loc[train])
        search_seconds = perf_counter() - start
    results = pd.DataFrame(search.cv_results_)
    results.to_csv(ROOT / f"{name}_search.csv", index=False)

    variants, rows, fold_rows = {}, [], []
    for version, model in (("baseline", baseline), ("tuned", search.best_estimator_)):
        cv_values = {}
        for key in metric_map:
            values = (baseline_cv[f"test_{key}"] if version == "baseline" else
                      np.array([search.cv_results_[f"split{i}_test_{key}"][search.best_index_] for i in range(len(cv))]))
            cv_values[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
            fold_rows += [{"version": version, "fold": i, "metric": key, "value": float(v)}
                          for i, v in enumerate(values, 1)]
        artifact = ARTIFACTS / f"{name}_{version}.joblib"
        joblib.dump(model, artifact)
        val_scores = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                      for k, v in scores(TASK, model, X.loc[val], y.loc[val]).items()}
        info = {"parameters": model_parameters(model), "cv": cv_values, "validation": val_scores,
                "artifact_sha256": digest(artifact),
                "fit_seconds": baseline_seconds if version == "baseline" else float(search.refit_time_),
                **projection_info(model)}
        coef = model.named_steps["model"].coef_.ravel()
        info["nonzero_coefficients"] = int(np.count_nonzero(np.abs(coef) > 1e-8))
        variants[version] = info
        rows += [{"version": version, "evaluation": "validation", **val_scores, "fit_seconds": info["fit_seconds"]},
                 {"version": version, "evaluation": "cv_mean", **{k: v["mean"] for k, v in cv_values.items()}},
                 {"version": version, "evaluation": "cv_std", **{k: v["std"] for k, v in cv_values.items()}}]
        print(f"{name}/{version}: CV F1={cv_values[PRIMARY]['mean']:.4f}  validation F1={val_scores[PRIMARY]:.4f}  "
              f"params={info['parameters']}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / f"{name}_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(ROOT / f"{name}_cv_folds.csv", index=False)

    b, t = (variants[v]["cv"][PRIMARY]["mean"] for v in ("baseline", "tuned"))
    selected = "tuned" if t > b else "baseline"
    metadata = {
        "name": name, "owner": "Fadi Adel Albert (23P0198)", "task": TASK, "family": "logistic",
        "representation": representation, "selected": selected, "selection_metric": PRIMARY,
        "selection_scope": "training-only stratified five-fold CV mean F1; baseline wins ties",
        "seed": config["random_seed"], "split_config": config["split"], "raw_features": list(X),
        "input_schema": {c: str(X[c].dtype) for c in X}, "data_audit": audit,
        "data_sha256": text_digest(data_path), "splits_sha256": text_digest(ROOT / "classification_splits.csv"),
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "duplicate_overlap": duplicate_overlap(X, train, val, test), "variants": variants,
        "search_space": space, "search_candidates": len(search.cv_results_["params"]),
        "search_seconds": search_seconds, "baseline_cv_seconds": baseline_cv_seconds,
        "threshold": 0.5, "test_evaluated_during_development": False,
        "previous_test_history": "Other team scripts (Tasks 3/5/6) already scored this holdout; "
                                 "Task 4 does not claim a new blind test.",
        "prediction_point": "Exploratory pre-arrival snapshot; booking-creation availability of some inputs is unverified.",
        "versions": {p: package_version(p) for p in ("numpy", "pandas", "scikit-learn", "joblib")},
    }
    write_json(frozen_path, metadata)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (version, model) in zip(axes, (("baseline", baseline), ("tuned", search.best_estimator_))):
        ConfusionMatrixDisplay.from_estimator(model, X.loc[val], y.loc[val], ax=ax, colorbar=False, cmap="Blues",
                                              display_labels=["Not canceled", "Canceled"], values_format="d")
        ax.set_title(f"Logistic {representation}: {version} (validation)")
    fig.tight_layout()
    fig.savefig(ROOT / f"{name}_confusion.png", dpi=150)
    plt.close(fig)
    return metadata


def develop(representations=REPRESENTATIONS):
    ROOT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cfg, data = settings(), load_data()
    data[8].to_csv(ROOT / "classification_splits.csv")
    frozen = {r: develop_one(r, data, cfg) for r in representations}
    if set(frozen) == set(REPRESENTATIONS):
        summarize(frozen, data)


def summarize(frozen, data):
    """Three-way comparison table and figures (training CV + validation only)."""
    rows = []
    for r, meta in frozen.items():
        for version, info in meta["variants"].items():
            rows.append({"representation": r, "version": version, "selected": version == meta["selected"],
                         "components": info["components"], "encoded_features": info["encoded_features"],
                         "explained_variance": info.get("explained_variance"),
                         **{f"cv_{k}": v["mean"] for k, v in info["cv"].items()},
                         "cv_F1_std": info["cv"]["F1"]["std"],
                         **{f"val_{k}": info["validation"][k] for k in
                            ("accuracy", "precision", "recall", "F1", "ROC_AUC", "PR_AUC")},
                         "fit_seconds": info["fit_seconds"],
                         "search_seconds": meta["search_seconds"], "parameters": json.dumps(info["parameters"])})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "comparison.csv", index=False)

    ASSETS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(REPRESENTATIONS))
    for offset, version, color in ((-0.2, "baseline", "#9db4d3"), (0.2, "tuned", "#2f5d9b")):
        part = table[table.version == version].set_index("representation").loc[list(REPRESENTATIONS)]
        axes[0].bar(x + offset, part.cv_F1, 0.38, yerr=part.cv_F1_std, color=color, label=f"{version} (CV)")
        axes[0].scatter(x + offset, part.val_F1, color="black", marker="D", s=18, zorder=3,
                        label="validation" if version == "tuned" else None)
    labels = []
    for r in REPRESENTATIONS:
        comps = frozen[r]["variants"][frozen[r]["selected"]]["components"]
        labels.append(f"{r}\n({comps} dims)")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0.6, 0.8)
    axes[0].set_ylabel("F1 (positive class = canceled)")
    axes[0].set_title("Logistic Regression: original vs PCA vs LDA")
    axes[0].legend(loc="lower right", fontsize=8)

    # Cumulative explained variance of a PCA fitted on the full training rows.
    _, _, _, _, train, *_rest = data
    X, y = data[9], data[10]
    prep = Pipeline([("preprocessing", build_preprocessor(TASK)), ("scaling", StandardScaler())])
    Z = prep.fit_transform(X.loc[train], y.loc[train])
    ratio = np.cumsum(PCA(svd_solver="full").fit(Z).explained_variance_ratio_)
    axes[1].plot(np.arange(1, len(ratio) + 1), ratio, color="#2f5d9b")
    for level in settings()["pca_grid"]["projection__n_components"]:
        k = int(np.searchsorted(ratio, level) + 1)
        axes[1].axhline(level, color="grey", lw=0.6, ls="--")
        axes[1].annotate(f"{level:.0%}: {k} comps", (k, level), textcoords="offset points", xytext=(5, -12), fontsize=8)
    axes[1].set_xlabel("Number of principal components")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_title(f"PCA on {Z.shape[1]} scaled encoded features (training rows)")
    fig.tight_layout()
    for path in (ROOT / "comparison.png", ASSETS / "task_4_representation_comparison.png"):
        fig.savefig(path, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    config, data_path, df, audit, train, val, test, cv, assignments, X, y = data
    for ax, r in zip(axes, REPRESENTATIONS):
        model = load_model(frozen[r])
        ConfusionMatrixDisplay.from_estimator(model, X.loc[val], y.loc[val], ax=ax, colorbar=False, cmap="Blues",
                                              display_labels=["Not canceled", "Canceled"], values_format="d")
        ax.set_title(f"{r} ({frozen[r]['selected']}) - validation")
    fig.tight_layout()
    fig.savefig(ASSETS / "task_4_validation_confusion.png", dpi=150)
    plt.close(fig)
    print(table[["representation", "version", "selected", "components", "cv_F1", "val_F1", "val_ROC_AUC"]]
          .to_string(index=False))


def load_model(meta, version=None):
    version = version or meta["selected"]
    path = ARTIFACTS / f"{meta['name']}_{version}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m src.classification.logistic_phase2 rebuild")
    if digest(path) != meta["variants"][version]["artifact_sha256"]:
        # Refits are deterministic in content but not byte-identical across machines.
        print(f"Note: {path.name} differs byte-wise from the recorded artifact (rebuilt locally).")
    return joblib.load(path)


def frozen_runs():
    runs = {}
    for r in REPRESENTATIONS:
        path = ROOT / f"logistic_{r}_frozen.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run develop first")
        runs[r] = json.loads(path.read_text())
    return runs


def rebuild():
    """Refit recorded parameters on the training rows only; no search, no test scoring."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cfg, data = settings(), load_data()
    _, _, _, _, train, val, _, _, _, X, y = data
    for r, meta in frozen_runs().items():
        for version, info in meta["variants"].items():
            path = ARTIFACTS / f"{meta['name']}_{version}.joblib"
            if path.exists():
                continue
            model = build_pipeline(r, cfg).set_params(**info["parameters"])
            with threadpool_limits(limits=cfg["threads"]), warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X.loc[train], y.loc[train])
            f1 = scores(TASK, model, X.loc[val], y.loc[val])["F1"]
            if not np.isclose(f1, info["validation"]["F1"], atol=1e-6):
                raise RuntimeError(f"{path.name}: validation F1 {f1:.6f} != recorded {info['validation']['F1']:.6f}")
            joblib.dump(model, path)
            print(f"rebuilt {path.name} (validation F1 {f1:.4f} matches)")


def final_test():
    """Score the frozen baseline/tuned pipelines on the reserved test rows exactly once."""
    destination = ROOT / "final_test.json"
    if destination.exists():
        print("Final test already recorded; returning the saved results (no re-scoring).")
        print(pd.read_csv(ROOT / "final_test_metrics.csv").to_string(index=False))
        return json.loads(destination.read_text())
    runs = frozen_runs()
    _, _, _, _, _, _, test, _, _, X, y = load_data()
    rows = []
    with threadpool_limits(limits=settings()["threads"]):
        for r, meta in runs.items():
            for version in ("baseline", "tuned"):
                result = scores(TASK, load_model(meta, version), X.loc[test], y.loc[test])
                rows.append({"representation": r, "version": version, "selected": version == meta["selected"],
                             "evaluation": "final_test", "rows": len(test),
                             **{k: float(v) for k, v in result.items()}})
    pd.DataFrame(rows).to_csv(ROOT / "final_test_metrics.csv", index=False)
    write_json(destination, {"results": rows, "frozen_sha256": {r: text_digest(ROOT / f"logistic_{r}_frozen.json")
                                                                 for r in runs},
                             "note": "Evaluated once after selection was frozen on training CV."})
    print(pd.DataFrame(rows).to_string(index=False))


def predict(records, representation="original"):
    """Saved-pipeline inference (never fits)."""
    from src.inference.task5 import validate_bookings
    X = validate_bookings(records)
    meta = frozen_runs()[representation]
    model = load_model(meta)
    probability = model.predict_proba(X)[:, 1]
    return {"task": TASK, "model": f"logistic_{representation}", "version": meta["selected"],
            "predictions": [{"IsCanceled": int(p >= 0.5), "P_canceled": float(p)} for p in probability]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["develop", "final-test", "rebuild", "predict"])
    parser.add_argument("--representation", choices=REPRESENTATIONS, default=None,
                        help="develop: only this one; predict: which pipeline (default original)")
    parser.add_argument("--input", help="predict: JSON booking list, e.g. examples/phase2_bookings.json")
    args = parser.parse_args()
    if args.action == "develop":
        develop((args.representation,) if args.representation else REPRESENTATIONS)
    elif args.action == "final-test":
        final_test()
    elif args.action == "rebuild":
        rebuild()
    else:
        if not args.input:
            parser.error("predict needs --input")
        with open(args.input, encoding="utf-8") as handle:
            records = json.load(handle)
        print(json.dumps(predict(records, args.representation or "original"), indent=2))


if __name__ == "__main__":
    main()
