"""Predict ADR or K-Means labels using saved pipelines; never train here."""

import argparse
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from src.preprocessing.booking import CATEGORICAL
from src.evaluation.task1_protocol import directories, read_json


def predict_bookings(bookings, task="regression", artifact_dir=None):
    paths = directories()
    artifacts = Path(artifact_dir) if artifact_dir else paths["artifacts"]
    data = pd.DataFrame(bookings).copy()
    if data.empty:
        raise ValueError("Supply at least one booking.")
    if task == "regression":
        metadata = read_json(paths["tables"] / "linear_frozen_selection.json")
        features = metadata["raw_features"]
        artifact = artifacts / f"linear_{metadata['selected_version']}.joblib"
    elif task == "clustering":
        metadata = read_json(paths["tables"] / "kmeans_metadata.json")
        features = metadata["features"]
        artifact = artifacts / "kmeans_optimized.joblib"
    else:
        raise ValueError("Task must be regression or clustering.")
    missing = sorted(set(features) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {missing}; use null for an unknown value.")
    X = data[features].copy()
    for column in features:
        if column not in CATEGORICAL or task == "clustering":
            X[column] = pd.to_numeric(X[column], errors="raise").astype(float)
            if np.isinf(X[column]).any() or X[column].lt(0).any():
                raise ValueError(f"{column} must be nonnegative and finite, or null.")
    if X.Adults.notna().any() and X.Adults.dropna().le(0).any():
        raise ValueError("This component's supported population requires Adults > 0.")
    if not artifact.exists():
        raise FileNotFoundError(f"Saved pipeline not found: {artifact}. Run its training command first.")
    model = joblib.load(artifact)
    output = model.predict(X)
    return {"task": task, "artifact": artifact.name,
            "predictions": output.astype(float if task == "regression" else int).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["regression", "clustering"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSON list of booking objects")
    args = parser.parse_args()
    print(json.dumps(predict_bookings(json.loads(args.input.read_text(encoding="utf-8")), args.task), indent=2))


if __name__ == "__main__":
    main()
