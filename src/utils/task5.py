"""Task 5 settings, output locations and JSON writing shared by its experiments and inference."""

import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.config import PROJECT_ROOT

REBUILT = "task_5_decision_tree_rebuilt.json"  # written next to pipelines refitted on a fresh clone


class ArtifactsExist(RuntimeError):
    """A rebuild was asked for, but the artifacts are already there. Nothing was changed."""


def task5_config():
    with (PROJECT_ROOT / "configs/phase2_task5.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def task5_paths(root=None):
    """Committed results under outputs/task5/; fitted pipelines under git-ignored artifacts/task5/."""
    root = Path(root) if root else PROJECT_ROOT
    return {"tables": root / "outputs/task5/tables", "figures": root / "outputs/task5/figures",
            "artifacts": root / "artifacts/task5"}


def output_dirs(root=None):
    paths = task5_paths(root)
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False,
                                     default=lambda o: o.item() if isinstance(o, np.generic) else str(o)) + "\n",
                          encoding="utf-8")
