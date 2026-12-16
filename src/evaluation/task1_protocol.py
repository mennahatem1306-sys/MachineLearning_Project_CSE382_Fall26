"""Task 1's explicit adoption of the existing reusable team protocol."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold, train_test_split

from src.preprocessing.booking import load_h2, task_features
from src.utils.config import PROJECT_ROOT, load_config


def task1_config():
    with (PROJECT_ROOT / "configs/phase2_task1.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def directories():
    requested = os.environ.get("CSE382_TASK1_RUN_DIR")
    run_root = PROJECT_ROOT / requested if requested else PROJECT_ROOT / "outputs/task1"
    paths = {
        "tables": run_root / "tables",
        "figures": run_root / "figures",
        "artifacts": PROJECT_ROOT / "artifacts" / (run_root.name if requested else "task1"),
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context():
    c = load_config()
    data_path = PROJECT_ROOT / c["paths"]["raw_data"]
    df, audit = load_h2(data_path)
    return c, df, audit, data_path


def supervised_split(df, config):
    """Same test-first row split and shuffled training CV as xgb_baseline.py."""
    seed, fractions = config["random_seed"], config["split"]
    if not np.isclose(sum(fractions[k] for k in ("train_size", "val_size", "test_size")), 1):
        raise ValueError("Split fractions must sum to one.")
    development, test = train_test_split(df.index, test_size=fractions["test_size"], random_state=seed)
    train, validation = train_test_split(
        development, test_size=fractions["val_size"] / (fractions["train_size"] + fractions["val_size"]),
        random_state=seed,
    )
    cv = list(KFold(n_splits=fractions["cv_folds"], shuffle=True, random_state=seed).split(train))
    assignments = pd.DataFrame({"split": "test", "cv_fold": 0}, index=df.index)
    assignments.index.name = "source_row"
    assignments.loc[train, "split"] = "train"
    assignments.loc[validation, "split"] = "validation"
    for fold, (_, held_out) in enumerate(cv, 1):
        assignments.loc[train[held_out], "cv_fold"] = fold
    return train, validation, test, cv, assignments


def duplicate_overlap(X, train, validation, test):
    """Quantify overlap without using held-out targets; does not change the split."""
    hashes = pd.util.hash_pandas_object(X, index=False)
    training = set(hashes.loc[train])
    return {
        "validation_rows_with_exact_raw_predictors_in_train": int(hashes.loc[validation].isin(training).sum()),
        "test_rows_with_exact_raw_predictors_in_train": int(hashes.loc[test].isin(training).sum()),
        "warning": "Random row splits and CV may share duplicate/related bookings; scores may be optimistic.",
    }


def provenance(config, audit, data_path):
    return {
        "data_sha256": sha256(data_path), "seed": config["random_seed"],
        "split_config": config["split"], "data_audit": audit,
        "protocol": "Existing booking.load_h2 + xgb_baseline test-first split; team confirmation pending",
        "prediction_point": "Exploratory pre-arrival ADR estimate; original booking-time availability not established",
        "previous_test_use": "Legacy scripts contain test evaluation; whether previously run is unknown. No fresh blind team-test claim.",
        "versions": {name: importlib.metadata.version(name) for name in
                     ["numpy", "pandas", "scikit-learn", "joblib", "matplotlib", "threadpoolctl"]},
    }
