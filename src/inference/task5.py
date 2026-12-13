"""Task 5 interfaces for the application (Task 6). They load saved artifacts only and never train.

    from src.inference.task5 import predict_cancellation, load_agglomerative_results

    predict_cancellation([{...booking...}])   # Decision Tree: P(canceled) and 0/1 prediction
    load_agglomerative_results()              # saved sample assignments, profiles, metrics, figures

AgglomerativeClustering cannot assign unseen bookings, so there is deliberately no clustering predict function.
Do not load joblib files from untrusted sources.
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.preprocessing.booking import CATEGORICAL, clean_category, task_features
from src.utils.task5 import REBUILT, task5_paths

REQUIRED = task_features("classification")
NUMERIC = [c for c in REQUIRED if c not in CATEGORICAL]
DT_COMMAND = "python -m src.classification.decision_tree_phase2"
REBUILD_COMMAND = f"{DT_COMMAND} --rebuild-artifacts"
AGG_COMMAND = "python -m src.clustering.agglomerative_phase2"
AGG_TABLES = {"labels": "cluster_labels.csv", "profiles": "cluster_profiles.csv", "comparison": "comparison.csv",
              "search": "search.csv", "metadata": "metadata.json", "stability": "stability.json",
              "baseline": "baseline_results.json", "optimized": "optimized_results.json"}
AGG_FIGURES = ["cluster_sizes", "dendrogram", "pca_2d", "search_silhouette", "metrics_comparison"]


class Task5ArtifactError(FileNotFoundError):
    """A saved Task 5 artifact is missing or does not match the frozen selection."""


def load_decision_tree(variant=None, root=None):
    """Return (fitted pipeline, info). variant: 'baseline' | 'tuned' | None (= the frozen selection)."""
    paths = task5_paths(root)
    frozen_path = paths["tables"] / "task_5_decision_tree_frozen_selection.json"
    if not frozen_path.exists():
        raise Task5ArtifactError(f"{frozen_path} not found. Regenerate with: {DT_COMMAND}")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    variant = variant or frozen["selected"]
    if variant not in frozen["pipeline_sha256"]:
        raise ValueError(f"variant must be one of {sorted(frozen['pipeline_sha256'])}")
    path = paths["artifacts"] / f"task_5_decision_tree_{variant}.joblib"
    if not path.exists():
        raise Task5ArtifactError(f"{path} not found (fitted pipelines are not in Git). Regenerate with: {REBUILD_COMMAND}")
    accepted, rebuilt = {frozen["pipeline_sha256"][variant]}, paths["artifacts"] / REBUILT
    if rebuilt.exists():  # joblib bytes differ between machines; the rebuild already checked the recorded metrics
        accepted.add(json.loads(rebuilt.read_text(encoding="utf-8"))["pipeline_sha256"][variant])
    if hashlib.sha256(path.read_bytes()).hexdigest() not in accepted:
        raise Task5ArtifactError(f"{path.name} does not match the frozen selection. Move the decision-tree files "
                                 f"out of {path.parent}, then regenerate with: {REBUILD_COMMAND}")
    try:
        pipeline = joblib.load(path)
    except Exception as error:  # verified file, so this is a library mismatch; unpickling can then fail in any way
        metadata = json.loads((paths["tables"] / "task_5_decision_tree_metadata.json").read_text(encoding="utf-8"))
        raise Task5ArtifactError(f"{path.name} cannot be loaded with scikit-learn {sklearn.__version__}; it was saved "
                                 f"with {metadata['versions']['scikit-learn']}. Install that version.") from error
    return pipeline, {"variant": variant, "selected": frozen["selected"], "threshold": frozen["threshold"]}


def _category(value):
    if isinstance(value, float) and np.isfinite(value) and value.is_integer():
        value = int(value)  # Agent/Company IDs sent as 9.0 mean "9"
    return clean_category(value)


def validate_bookings(records):
    """DataFrame of the 20 required raw columns, or ValueError. Extra keys are ignored; null means unknown
    (imputed); unseen categories are accepted and ignored by the encoder."""
    records = [records] if isinstance(records, dict) else list(records)
    if not records:
        raise ValueError("No booking records given.")
    df = pd.DataFrame(records)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[REQUIRED].copy()
    for column in NUMERIC:
        values = pd.to_numeric(df[column], errors="coerce")
        if (values.isna() & df[column].notna()).any():
            raise ValueError(f"{column} must be numeric.")
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError(f"{column} must be finite and non-negative.")
        df[column] = values.astype(float)
    if (df["Adults"].dropna() <= 0).any():
        raise ValueError("Adults must be greater than 0 (rows with Adults <= 0 are outside the training population).")
    for column in CATEGORICAL:
        df[column] = df[column].map(_category)
    return df


def predict_cancellation(records, variant=None, root=None):
    """Response: {'task', 'target', 'model', 'variant', 'threshold', 'positive_class', 'predictions':
    [{'IsCanceled_pred': 0|1, 'P_canceled': float}, ...]} in input order."""
    pipeline, info = load_decision_tree(variant, root)
    X = validate_bookings(records)
    proba = pipeline.predict_proba(X)[:, 1]
    return {"task": "classification", "target": "IsCanceled", "model": "decision_tree", "variant": info["variant"],
            "threshold": info["threshold"], "positive_class": "1 = canceled",
            "predictions": [{"IsCanceled_pred": int(p > info["threshold"]), "P_canceled": float(p)} for p in proba]}


def load_agglomerative_results(root=None):
    """Saved Agglomerative results: historical assignments of the 8,000-booking sample, not predictions."""
    paths = task5_paths(root)
    files = {key: paths["tables"] / f"task_5_agglomerative_{name}" for key, name in AGG_TABLES.items()}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise Task5ArtifactError(f"Missing Agglomerative results {missing}. Regenerate with: {AGG_COMMAND}")
    out = {key: json.loads(p.read_text(encoding="utf-8")) for key, p in files.items() if p.suffix == ".json"}
    out["labels"] = pd.read_csv(files["labels"], index_col="source_row")
    out["profiles"] = pd.read_csv(files["profiles"], index_col=0)
    out["comparison"] = pd.read_csv(files["comparison"])
    out["search"] = pd.read_csv(files["search"])
    out["figures"] = {name: paths["figures"] / f"task_5_agglomerative_{name}.png" for name in AGG_FIGURES
                      if (paths["figures"] / f"task_5_agglomerative_{name}.png").exists()}
    out["predict_supported"] = False
    out["note"] = ("Historical cluster assignments of the saved sample only; AgglomerativeClustering cannot "
                   "assign unseen bookings.")
    return out
