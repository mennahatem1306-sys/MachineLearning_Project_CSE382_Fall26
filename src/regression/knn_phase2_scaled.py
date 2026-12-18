"""Compare KNN settings with scaled numeric inputs."""

from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from src.preprocessing.booking import build_preprocessor, load_h2, task_features


def main():
    """Scale numeric features, then compare baseline and tuned KNN."""
    root = Path(__file__).resolve().parents[2]

    # Load bookings and reuse the saved regression splits.
    bookings, _ = load_h2(root / "data/raw/H2.csv")
    splits = pd.read_csv(
        root / "outputs/xgb_regression_splits.csv",
        index_col="source_row",
    )

    if not splits.index.is_unique or not bookings.index.sort_values().equals(
        splits.index.sort_values()
    ):
        raise ValueError("Saved split rows do not match the eligible H2 rows.")

    print(splits["split"].value_counts().to_string())

    train_rows = splits.index[splits["split"].eq("train")]
    validation_rows = splits.index[splits["split"].eq("validation")]
    features = task_features("regression")


    # Build the booking preprocessing and KNN model.
    pipeline = Pipeline([
        ("preprocessing", build_preprocessor("regression")),
        ("model", KNeighborsRegressor(
            n_neighbors=5, weights="uniform", metric="euclidean"
        )),
    ])
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    numeric_imputer = next(
        transformer for name, transformer, _ in columns.transformers
        if name == "numeric"
    )
    pipeline.set_params(
        preprocessing__columns__numeric=Pipeline([
            ("impute", numeric_imputer),
            ("scale", StandardScaler()),
        ])
    )
    with threadpool_limits(limits=4):
        pipeline.fit(bookings.loc[train_rows, features], bookings.loc[train_rows, "ADR"])
        predictions = pipeline.predict(bookings.loc[validation_rows, features])

    actual = bookings.loc[validation_rows, "ADR"]
    print(f"Validation MAE:  {mean_absolute_error(actual, predictions):.4f}")
    print(f"Validation RMSE: {root_mean_squared_error(actual, predictions):.4f}")
    print(f"Validation R2:   {r2_score(actual, predictions):.4f}")


    # Tune using the saved training folds only.
    train_folds = splits.loc[train_rows, "cv_fold"]
    if set(train_folds.unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected five saved CV folds for the training rows.")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "model__n_neighbors": [5, 15, 30],
            "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"],
        },
        scoring="neg_mean_absolute_error",
        cv=PredefinedSplit(test_fold=train_folds.to_numpy() - 1),
        n_jobs=1,
        verbose=2,
        error_score="raise",
    )

    with threadpool_limits(limits=4):
        search.fit(bookings.loc[train_rows, features], bookings.loc[train_rows, "ADR"])
        tuned_predictions = search.predict(bookings.loc[validation_rows, features])

    print(f"Best KNN parameters: {search.best_params_}")
    print(f"Best mean CV MAE: {-search.best_score_:.4f}")
    print(f"Tuned validation MAE: {mean_absolute_error(actual, tuned_predictions):.4f}")
    print(f"Tuned validation RMSE: {root_mean_squared_error(actual, tuned_predictions):.4f}")
    print(f"Tuned validation R2: {r2_score(actual, tuned_predictions):.4f}")

    # Save the search scores and selected pipeline.
    tables_dir = root / "outputs/tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame(search.cv_results_)
    results["mean_cv_mae"] = -results["mean_test_score"]
    results["std_cv_mae"] = results["std_test_score"]
    columns = [
        "rank_test_score",
        "param_model__n_neighbors",
        "param_model__metric",
        "param_model__weights",
        "mean_cv_mae",
        "std_cv_mae",
    ]
    results.sort_values("rank_test_score")[columns].to_csv(
        tables_dir / "knn_phase2_scaled_search.csv", index=False
    )

    artifact_dir = root / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, artifact_dir / "knn_phase2_scaled_tuned.joblib")
    print("KNN search table and tuned pipeline saved.")
if __name__ == "__main__":
    main()