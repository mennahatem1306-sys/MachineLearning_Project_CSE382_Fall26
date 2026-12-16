"""Run the Milestone 1 baselines (XGBoost, Decision Tree, Agglomerative clustering)."""

import argparse
from pathlib import Path

from src.utils.config import PROJECT_ROOT, load_config


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    task1 = commands.add_parser("task1", help="Phase 2 Linear Regression and K-Means package")
    task1.add_argument("--component", choices=["regression", "kmeans", "all", "final-test"], default="all")
    task1.add_argument("--run-dir", type=Path, help="Separate output run; preserves frozen results")
    predict = commands.add_parser("predict", help="Predict using Task 1 saved artifacts without retraining")
    predict.add_argument("--task", choices=["regression", "clustering"], required=True)
    predict.add_argument("--input", type=Path, required=True, help="JSON list of booking objects")
    predict.add_argument("--run-dir", type=Path, help="Use metadata and artifacts for a separate run")
    train = commands.add_parser("train")
    train.add_argument("--task", choices=["regression", "classification"], required=True)
    train.add_argument("--model", choices=["xgboost", "decision_tree"], required=True)
    train.add_argument("--data", type=Path, default=PROJECT_ROOT / config["paths"]["raw_data"])
    train.add_argument("--outputs", type=Path, default=PROJECT_ROOT / "outputs")
    train.add_argument("--artifacts", type=Path, default=PROJECT_ROOT / config["paths"]["artifacts_dir"])
    cluster = commands.add_parser("cluster")
    cluster.add_argument("--algorithm", choices=["agglomerative"], required=True)
    cluster.add_argument("--search", action="store_true", help="optional parameter search (not the baseline)")
    cluster.add_argument("--stability", action="store_true", help="optional resampling stability check")
    cluster.add_argument("--data", type=Path, default=PROJECT_ROOT / config["paths"]["raw_data"])
    cluster.add_argument("--outputs", type=Path, default=PROJECT_ROOT / "outputs")
    cluster.add_argument("--artifacts", type=Path, default=PROJECT_ROOT / config["paths"]["artifacts_dir"])
    args = parser.parse_args()
    if getattr(args, "run_dir", None):
        import os
        os.environ["CSE382_TASK1_RUN_DIR"] = str(args.run_dir)
    if args.command == "task1":
        if args.component == "final-test":
            from src.regression.linear_phase2 import final_evaluate
            final_evaluate()
            return
        if args.component in ("regression", "all"):
            from src.regression.linear_phase2 import develop
            develop()
        if args.component in ("kmeans", "all"):
            from src.clustering.kmeans_phase2 import run
            run()
        return
    if args.command == "predict":
        import json
        from src.inference.task1 import predict_bookings
        print(json.dumps(predict_bookings(json.loads(args.input.read_text(encoding="utf-8")), args.task), indent=2))
        return
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    if args.command == "cluster":
        from src.clustering.agglomerative import run
        run(args.data, args.outputs / "tables", args.outputs / "figures", args.artifacts,
            run_search=args.search, run_stability=args.stability)
        return
    if args.model == "decision_tree":
        if args.task != "classification":
            parser.error("--model decision_tree is only available for --task classification")
        from src.classification.decision_tree import train as train_decision_tree
        train_decision_tree(args.data, args.outputs, args.artifacts)
        return
    if args.task == "regression":
        from src.regression.xgb_regression import build_pipeline
    else:
        from src.classification.xgb_classification import build_pipeline
    from src.evaluation.xgb_baseline import train_baseline
    train_baseline(args.task, build_pipeline(), args.data, args.outputs, args.artifacts)


if __name__ == "__main__":
    main()
