"""Standalone Task 3 saved-pipeline inference (never trains)."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from src.evaluation.phase2_supervised import ROOT, load_model
from src.inference.task5 import validate_bookings


def predict_bookings(records, task="regression"):
    if task not in ("regression", "classification"):
        raise ValueError("Task must be regression or classification")
    X = validate_bookings(records)
    for column in ("MarketSegment", "DistributionChannel"):
        if X[column].eq("Undefined").any():
            raise ValueError(f"{column}=Undefined is outside the training population")
    meta = json.loads((ROOT / f"xgboost_{task}_original_frozen.json").read_text())
    model = load_model(meta)
    with threadpool_limits(limits=4):
        predicted = model.predict(X)
        probability = model.predict_proba(X)[:, 1] if task == "classification" else None
    return {"task": task, "model": "xgboost", "version": meta["selected"],
            "predictions": ([{"ADR": float(v)} for v in predicted] if probability is None else
                            [{"IsCanceled": int(v), "P_canceled": float(p)} for v, p in zip(predicted, probability)])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["regression", "classification"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSON object or list; see examples/task1_bookings.json")
    args = parser.parse_args()
    try:
        print(json.dumps(predict_bookings(json.loads(args.input.read_text()), args.task), indent=2))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
