"""Task 5 quality control on saved results. Nothing is fitted, selected or overwritten.

    python -m src.evaluation.task5_qc

1. Scores the saved baseline and optimized Agglomerative labels under the same reference distances, so the two
   configurations can be compared (their native silhouettes use different distances).
2. Describes when Country, TotalOfSpecialRequests and RequiredCarParkingSpaces are known, and how much the frozen
   Decision Tree pipelines rely on them. Development rows only; test rows are never read.
"""

from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_samples
from sklearn.pipeline import Pipeline

from src.classification.decision_tree_phase2 import check_committed_split, evaluate, shared_split, assignments
from src.inference.task5 import load_agglomerative_results, load_decision_tree
from src.preprocessing.booking import TARGETS, load_h2, task_features
from src.utils.config import PROJECT_ROOT, load_config
from src.utils.task5 import task5_paths, write_json

REFERENCES = ("euclidean", "manhattan", "cosine")
TIMING = ["Country", "TotalOfSpecialRequests", "RequiredCarParkingSpaces"]
DISTANCES_FILE = "task_5_agglomerative_reference_distances.csv"
MASKING_FILE = "task_5_decision_tree_timing_masking.csv"
TIMING_FILE = "task_5_feature_timing.json"


def reference_distances(root=None):
    """Both saved partitions under every reference distance, on the same rows and the same scaled matrix."""
    saved = load_agglomerative_results(root)
    preprocessor = joblib.load(task5_paths(root)["artifacts"] / "task_5_agglomerative_preprocessor.joblib")
    X = preprocessor.transform(saved["labels"][saved["metadata"]["features"]])
    rows = []
    for name in ("baseline", "optimized"):
        labels, native = saved["labels"][f"{name}_cluster"].to_numpy(), saved[name]["params"]["metric"]
        davies_bouldin = davies_bouldin_score(X, labels)
        for metric in REFERENCES:
            s = silhouette_samples(X, labels, metric=metric)
            if metric == native and not np.isclose(s.mean(), saved[name][f"silhouette_{native}"], rtol=0, atol=1e-9):
                raise RuntimeError(f"{name}: the saved native silhouette is not reproduced.")
            rows.append({"configuration": name, "reference_distance": metric, "is_native": metric == native,
                         "silhouette": s.mean(), "share_negative": (s < 0).mean(),
                         "mean_of_cluster_means": np.mean([s[labels == c].mean() for c in np.unique(labels)]),
                         "davies_bouldin_euclidean": davies_bouldin})
    return pd.DataFrame(rows)


def timing_evidence(df):
    """Descriptive only. Uses the final status, so it may never feed a model."""
    y, status = df["IsCanceled"], df["ReservationStatus"]
    groups = {"Country": df["Country"].eq("PRT"), "TotalOfSpecialRequests": df["TotalOfSpecialRequests"].gt(0),
              "RequiredCarParkingSpaces": df["RequiredCarParkingSpaces"].gt(0)}
    described = {"Country": "PRT", "TotalOfSpecialRequests": "at least 1 request",
                 "RequiredCarParkingSpaces": "at least 1 space"}
    return {name: {"group": described[name], "rows_in_group": int(mask.sum()),
                   "cancel_rate_in_group": float(y[mask].mean()), "cancel_rate_outside": float(y[~mask].mean()),
                   "share_in_group_by_final_status": mask.groupby(status).mean().to_dict()}
            for name, mask in groups.items()}


def masking(X, y, threshold, root=None):
    """Frozen pipelines scored with the named inputs unknown (null), as an application would send them."""
    cases = {"as recorded": [], **{f"{c} unknown": [c] for c in TIMING}, "all three unknown": TIMING}
    rows = []
    for variant in ("baseline", "tuned"):
        pipeline, _ = load_decision_tree(variant, root)
        for case, columns in cases.items():
            masked = X.copy()
            masked[columns] = np.nan
            metrics, _ = evaluate(pipeline, masked, y, threshold)
            rows.append({"model": variant, "inputs": case, **metrics})
    return pd.DataFrame(rows)


def run(df=None, root=None):
    tables = task5_paths(root)["tables"]
    outputs = [tables / name for name in (DISTANCES_FILE, MASKING_FILE, TIMING_FILE)]
    if any(path.exists() for path in outputs):
        raise RuntimeError("Task 5 quality-control files already exist; nothing was overwritten.")
    blocked = RuntimeError("Quality control must not fit a model.")
    with patch.object(Pipeline, "fit", side_effect=blocked), \
            patch.object(AgglomerativeClustering, "fit", side_effect=blocked):
        distances = reference_distances(root)
        config, real = load_config(), df is None
        if real:
            df, _ = load_h2(PROJECT_ROOT / config["paths"]["raw_data"])
        X, y = df[task_features("classification")], df[TARGETS["classification"]].astype(int)
        train, validation, _ = shared_split(df, y, config)
        if real:
            check_committed_split(assignments(df.index, train, validation))
        evidence = timing_evidence(df.loc[train.append(validation)])
        masked = masking(X.loc[validation], y.loc[validation], load_decision_tree(root=root)[1]["threshold"], root)
    distances.to_csv(outputs[0], index=False)
    masked.to_csv(outputs[1], index=False)
    write_json({"rows": "development rows only (train + validation); test rows not read",
                "development_rows": len(train) + len(validation), "features": evidence,
                "masking_note": "Frozen pipelines, no refit. Unknown Country becomes Other; unknown counts become the "
                                "training median. This measures reliance on the recorded values; it does not estimate "
                                "a model trained without them."}, outputs[2])
    return distances, evidence, masked


if __name__ == "__main__":
    for result in run():
        print(result.round(4).to_string(index=False) if isinstance(result, pd.DataFrame) else result, end="\n\n")
