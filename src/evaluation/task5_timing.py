"""Task 5 sensitivity: does the data support a prediction point, and how much does Country matter?

    python -m src.evaluation.task5_timing

Training and validation rows only; the final test split is never read. The frozen pipelines, their selection and
every existing result stay as they are. The models fitted here are exploratory: they are scored, then discarded.
"""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.classification.decision_tree import build_pipeline
from src.classification.decision_tree_phase2 import (SCORING, _summary, assignments, check_committed_split, evaluate,
                                                     shared_split)
from src.inference.task5 import load_decision_tree
from src.preprocessing.booking import TARGETS, load_h2, task_features
from src.utils.config import PROJECT_ROOT, load_config
from src.utils.task5 import task5_paths, write_json

CUTOFF_FILE = "task_5_prediction_cutoff.json"
COUNTRY_FILE = "task_5_country_sensitivity.csv"


def days_before_arrival(df):
    """Days from the last status change to arrival: 1 is the day-before-arrival cutoff, 0 the arrival day."""
    arrival = pd.to_datetime(df["ArrivalDateYear"].astype(int).astype(str) + "-" + df["ArrivalDateMonth"] + "-"
                             + df["ArrivalDateDayOfMonth"].astype(int).astype(str), format="%Y-%B-%d")
    return (arrival - pd.to_datetime(df["ReservationStatusDate"])).dt.days


def undecided_at_cutoff(df):
    """Bookings that existed by the day before arrival and were not yet recorded as canceled on that day."""
    canceled_by_cutoff = df["ReservationStatus"].eq("Canceled") & days_before_arrival(df).ge(1)
    return ~canceled_by_cutoff & df["LeadTime"].ge(1)


def cutoff_audit(df):
    days, canceled = days_before_arrival(df), df["ReservationStatus"].eq("Canceled")
    gap, undecided = days[canceled], df[undecided_at_cutoff(df)]
    return {
        "rows": len(df), "cutoff": "arrival date minus one day",
        "missing_status_dates": int(days.isna().sum()),
        "cancellations": {
            "total": int(canceled.sum()), "before_cutoff": int((gap > 1).sum()), "on_cutoff_day": int((gap == 1).sum()),
            "on_arrival_day": int((gap == 0).sum()), "after_arrival": int((gap < 0).sum()),
            "share_recorded_by_cutoff": float((gap >= 1).mean()), "median_days_before_arrival": float(gap.median()),
            "dated_before_booking_creation": int((gap > df.loc[canceled, "LeadTime"]).sum())},
        "no_shows": {"total": int(df["ReservationStatus"].eq("No-Show").sum()),
                     "recorded_on_arrival_day": int((days[df["ReservationStatus"].eq("No-Show")] == 0).sum())},
        "created_on_arrival_day": int(df["LeadTime"].eq(0).sum()),
        "undecided_at_cutoff": {"rows": len(undecided), "canceled": int(undecided["ReservationStatus"].eq("Canceled").sum()),
                                "no_show": int(undecided["ReservationStatus"].eq("No-Show").sum()),
                                "positive_rate": float(undecided["IsCanceled"].mean())}}


def without_country(X):
    """A constant Country carries no information, so the shared preprocessing runs unchanged without it."""
    return X.assign(Country="Excluded")


def country_sensitivity(X, y, train, validation, config, root=None, n_jobs=-1):
    """A: frozen pipelines with Country unknown. B: the same two configurations refitted without Country."""
    meta = json.loads((task5_paths(root)["tables"] / "task_5_decision_tree_metadata.json").read_text(encoding="utf-8"))
    folds = StratifiedKFold(config["split"]["cv_folds"], shuffle=True, random_state=config["random_seed"])
    X_val, y_val, X_free = X.loc[validation], y.loc[validation], without_country(X)
    rows = []

    def add(model, case, metrics, cv=None):
        rows.append({"model": model, "case": case, **{f"validation_{k}": v for k, v in metrics.items()},
                     **({f"cv_{m}_{s}": cv[m][s] for m in SCORING for s in ("mean", "std")} if cv else {})})

    for model in ("baseline", "tuned"):
        frozen, info = load_decision_tree(model, root)
        add(model, "frozen, as recorded", evaluate(frozen, X_val, y_val, info["threshold"])[0], meta[model]["cv"])
        add(model, "A: frozen, Country unknown", evaluate(frozen, X_val.assign(Country=np.nan), y_val, info["threshold"])[0])
        params = {**meta["baseline"]["model_parameters"], **(meta["tuned"]["best_params"] if model == "tuned" else {})}
        params = {f"model__{k}": v for k, v in params.items()}
        cv = cross_validate(build_pipeline().set_params(**params), X_free.loc[train], y.loc[train], cv=folds,
                            scoring=SCORING, n_jobs=n_jobs)
        exploratory = build_pipeline().set_params(**params).fit(X_free.loc[train], y.loc[train])
        add(model, "B: exploratory, trained without Country",
            evaluate(exploratory, X_free.loc[validation], y_val, info["threshold"])[0], _summary(cv))
    return pd.DataFrame(rows)


def run(df=None, root=None, n_jobs=-1):
    outputs = [task5_paths(root)["tables"] / name for name in (CUTOFF_FILE, COUNTRY_FILE)]
    if any(path.exists() for path in outputs):
        raise RuntimeError("Task 5 timing results already exist; nothing was overwritten.")
    config, real = load_config(), df is None
    if real:
        df, _ = load_h2(PROJECT_ROOT / config["paths"]["raw_data"])
    X, y = df[task_features("classification")], df[TARGETS["classification"]].astype(int)
    train, validation, _ = shared_split(df, y, config)
    if real:
        check_committed_split(assignments(df.index, train, validation))
    audit = cutoff_audit(df.loc[train.append(validation)])
    audit["scope"] = "development rows only (train + validation); test rows not read"
    rows = validation[undecided_at_cutoff(df.loc[validation])]
    audit["frozen_pipelines_on_undecided_validation_rows"] = {}
    for model in ("baseline", "tuned"):
        pipeline, info = load_decision_tree(model, root)
        audit["frozen_pipelines_on_undecided_validation_rows"][model] = {
            "rows": len(rows), **evaluate(pipeline, X.loc[rows], y.loc[rows], info["threshold"])[0]}
    table = country_sensitivity(X, y, train, validation, config, root, n_jobs)
    write_json(audit, outputs[0])
    table.to_csv(outputs[1], index=False)
    return audit, table


if __name__ == "__main__":
    audit, table = run()
    print(json.dumps(audit, indent=2))
    print(table.set_index(["model", "case"]).T.round(4).to_string())
