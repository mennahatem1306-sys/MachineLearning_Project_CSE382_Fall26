"""Evaluate baseline and tuned KNN on the test set; reuse saved results."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from src.preprocessing.booking import load_h2, task_features


def main():
    """Return saved test scores, or evaluate once if no results exist."""
    root = Path(__file__).resolve().parents[2]
    output = root / "outputs/tables/knn_phase2_final_test.csv"

    if output.exists():
        print(pd.read_csv(output).to_string(index=False))
        return

    tuned = joblib.load(root / "artifacts/knn_phase2_tuned.joblib")
    baseline = clone(tuned).set_params(
        model__n_neighbors=5,
        model__metric="euclidean",
        model__weights="uniform",
    )

    bookings, _ = load_h2(root / "data/raw/H2.csv")
    splits = pd.read_csv(
        root / "outputs/xgb_regression_splits.csv", index_col="source_row"
    )
    if not splits.index.is_unique or not bookings.index.sort_values().equals(
        splits.index.sort_values()
    ):
        raise ValueError("Saved split rows do not match the eligible H2 rows.")

    features = task_features("regression")
    train = splits.index[splits["split"].eq("train")]
    test = splits.index[splits["split"].eq("test")]
    actual = bookings.loc[test, "ADR"]

    results = []
    with threadpool_limits(limits=4):
        baseline.fit(bookings.loc[train, features], bookings.loc[train, "ADR"])
        for name, model in [("baseline", baseline), ("tuned", tuned)]:
            predicted = model.predict(bookings.loc[test, features])
            results.append({
                "model": name,
                "test_rows": len(test),
                "mae": mean_absolute_error(actual, predicted),
                "rmse": root_mean_squared_error(actual, predicted),
                "r2": r2_score(actual, predicted),
            })

    table = pd.DataFrame(results)
    table.to_csv(output, index=False)
    print(table.round(4).to_string(index=False))
    print(f"Saved: {output.relative_to(root)}")


if __name__ == "__main__":
    main()