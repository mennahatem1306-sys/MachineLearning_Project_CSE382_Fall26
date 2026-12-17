"""Rebuild Task 3 report text/figures from frozen, measured results only."""

import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import phase2_supervised as exp
from src.preprocessing.booking import load_h2
from src.utils.config import PROJECT_ROOT

import matplotlib.pyplot as plt
import pandas as pd


def build():
    report_dir = PROJECT_ROOT / "reports/phase2"
    assets = report_dir / "assets"
    regression = json.loads((exp.ROOT / "xgboost_regression_original_frozen.json").read_text())
    classification = json.loads((exp.ROOT / "xgboost_classification_original_frozen.json").read_text())
    final = json.loads((exp.ROOT / "final_task3.json").read_text())
    df, _ = load_h2(PROJECT_ROOT / "data/raw/H2.csv")
    split = pd.read_csv(exp.ROOT / "regression_splits.csv", index_col="source_row")
    val = split.index[split.split.eq("validation")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, version in zip(axes, ("baseline", "tuned")):
        prediction = exp.load_model(regression, version).predict(df.loc[val, regression["raw_features"]])
        ax.hexbin(df.loc[val, "ADR"], prediction, gridsize=50, bins="log", mincnt=1, cmap="Blues")
        low, high = min(df.loc[val, "ADR"].min(), prediction.min()), max(df.loc[val, "ADR"].max(), prediction.max())
        ax.plot([low, high], [low, high], "--", color="#c66442")
        ax.set(title=f"XGBoost {version}: validation", xlabel="Actual ADR", ylabel="Predicted ADR")
    fig.savefig(assets / "task_3_regression_validation.png", dpi=160)
    plt.close(fig)
    shutil.copyfile(exp.ROOT / "xgboost_classification_original_confusion.png", assets / "task_3_classification_confusion.png")
    lines = ["# Task 3: XGBoost Regression + Classification", "",
             "**Owner: Rodina Mohamed | ID: 23P0191 | GitHub: Rodina761**", "",
             "### Objective and protocol", "",
             "Implement baseline and tuned XGBoost for ADR and IsCanceled using H2 only. The reusable experiment runner is "
             "src/evaluation/phase2_supervised.py; standalone saved-model inference is src/inference/xgboost_phase2.py. "
             "The common booking policy retains 78,936 of 79,330 source rows: Undefined market/channel rows and Adults <= 0 "
             "are excluded. It retains 25,885 exact duplicate rows; exclusion rules restrict the supported population.", "",
             "The exact existing source-row assignments and training CV folds are checked before fitting. Both tasks use "
             "55,254 training, 11,841 validation and 11,841 final-test rows, seed 42 and test-first 70/15/15 splits. "
             "Classification is stratified; regression uses shuffled KFold and classification StratifiedKFold (five folds). "
             "Country grouping, median/constant imputation and one-hot encoding are fitted inside each training fold. "
             "The tree models use dense one-hot features without scaling. Artifacts remain fitted on training rows only.", "",
             "### Hyperparameter optimization", "",
             "The baseline uses XGBoost defaults except seed 42 and a four-thread resource limit. Each task evaluates "
             "eight RandomizedSearchCV candidates on the same five training folds. Search space: 100/200/300 trees, "
             "depth 3/5/7, learning rate 0.03/0.1/0.2, min_child_weight 1/5, subsample 0.8/1.0, "
             "colsample_bytree 0.8/1.0 and reg_lambda 1/5. Search random_state=42. Selection minimizes mean CV MAE "
             "for regression and maximizes mean CV F1 for classification; baseline wins exact ties. "
             "Validation results are diagnostic. Selection CV is not nested and can be optimistic. There is no early "
             "stopping, target clipping, class weighting or threshold search. Classification uses predict() at the default 0.5 threshold.", ""]
    for meta in (regression, classification):
        task = meta["task"]
        metrics = ["MAE", "RMSE", "R2"] if task == "regression" else ["accuracy", "precision", "recall", "F1", "ROC_AUC", "PR_AUC"]
        lines += [f"### {task.title()} results", "", "| Version / evaluation | " + " | ".join(metrics) + " |", "| --- | " + " | ".join(["---:"] * len(metrics)) + " |"]
        for version, info in meta["variants"].items():
            for evaluation in ("CV mean", "CV std", "Validation", "Final test"):
                if evaluation.startswith("CV"):
                    values = [info["cv"][m]["mean" if evaluation == "CV mean" else "std"] for m in metrics]
                elif evaluation == "Validation":
                    values = [info["validation"][m] for m in metrics]
                else:
                    row = next(r for r in final["results"] if r["name"] == meta["name"] and r["version"] == version)
                    values = [row[m] for m in metrics]
                lines.append(f"| {version} / {evaluation} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
        lines += ["", f"Selected version: **{meta['selected']}**. Best searched parameters: `" + json.dumps(meta["variants"]["tuned"]["parameters"]) + "`.", "",
                  f"Baseline fit: {meta['variants']['baseline']['fit_seconds']:.3f} s; tuned refit: {meta['variants']['tuned']['fit_seconds']:.3f} s; "
                  f"baseline CV: {meta['baseline_cv_seconds']:.2f} s; complete search including refit: {meta['search_seconds']:.2f} s. "
                  "Fit time includes preprocessing; elapsed times depend on machine load.", ""]
    lines += ["### Interpretation and leakage audit", "",
              "Tuning lowers regression CV MAE and improves classification CV F1. RMSE exceeds MAE because larger errors "
              "have greater influence. A useful cancellation ranking does not establish calibrated probabilities or a "
              "business-optimal threshold. The final test is evaluated after the configuration is frozen; repeated commands "
              "return the saved ledger. Existing team scripts already used these holdouts, so these are descriptive final "
              "scores and not a newly blind team test.", "",
              "The prediction point is an exploratory pre-arrival snapshot. Final reservation status/date, assigned room, "
              "booking changes, waiting-list duration and deposit type are excluded; IsCanceled is excluded from ADR "
              "inputs, and ADR from cancellation inputs. Source-history variables, country, special requests and parking "
              "still require booking-time availability verification. Remaining fields are not certified as available at "
              "booking creation. Duplicate/related bookings can cross random splits; a future temporal/group split could "
              "produce lower scores. Task 3 raw predictor overlap with training: regression validation "
              f"{regression['duplicate_overlap']['validation_rows_with_exact_raw_predictors_in_train']:,} rows; classification validation "
              f"{classification['duplicate_overlap']['validation_rows_with_exact_raw_predictors_in_train']:,} rows.", "",
              "![Regression validation predictions](assets/task_3_regression_validation.png)", "",
              "Figure T3.1. Full-range held-out validation predictions; no errors or targets are clipped.", "",
              "![Cancellation validation confusion matrices](assets/task_3_classification_confusion.png)", "",
              "Figure T3.2. Baseline and tuned validation confusion matrices, positive class = canceled.", "",
              "### Reproduction and application handover", "", "```bash",
              "python -m pip install -r requirements-phase2.txt",
              "python -m src.evaluation.phase2_supervised develop --suite task3",
              "python -m src.evaluation.phase2_supervised rebuild",
              "python -m src.evaluation.phase2_supervised final-test --suite task3",
              "python -m src.inference.xgboost_phase2 --task regression --input examples/task1_bookings.json",
              "python -m src.inference.xgboost_phase2 --task classification --input examples/task1_bookings.json", "```", "",
              "A fresh clone already contains frozen results: develop preserves those results, while rebuild regenerates "
              "missing fitted pipelines from the recorded parameters and checks validation metrics before saving. "
              "It performs no search or test scoring. Models are loaded with integrity checks, and inference never fits. "
              "The required 20 raw columns and their types are recorded in each frozen JSON; use the complete booking "
              "example and JSON null for unknown values. Extra fields are ignored, unseen categories are encoded safely, "
              "and invalid numeric inputs are rejected. Output is ADR or IsCanceled plus P_canceled in input order.", "",
              "Results, per-fold values, all search candidates, split assignments, dataset hashes, library versions, "
              "best settings and timing are under outputs/task3_6/. Git excludes artifacts/task3_6/*.joblib; these remain "
              "available locally for the discussion. Text-file checks recognize LF/CRLF line-ending differences without "
              "accepting changed values. Source datasets are not rewritten.", "",
              "Contribution: Rodina implemented the search/freeze/rebuild workflow, ran both experiments, added inference "
              "and protocol tests, and generated this report from measured outputs. This builds on the team's shared "
              "booking preprocessing and split policy. Task 6 separately compares model families for deployment.", ""]
    section = "\n".join(lines)
    (report_dir / "TASK3_HANDOVER.md").write_text(section)
    combined = report_dir / "FINAL_REPORT.md"
    text = combined.read_text()
    start, end = text.index("# Task 3:"), text.index("# Task 4:")
    text = text[:start] + section + "\n" + text[end:]
    # Add only the known student's identity; leave other team details for their owners.
    empty_row = "| ______________________________ | __________________ | __________________ |"
    if "| Rodina Mohamed | 23P0191 | Rodina761 |" not in text:
        text = text.replace(empty_row, "| Rodina Mohamed | 23P0191 | Rodina761 |", 1)
    combined.write_text(text)


if __name__ == "__main__":
    build()
