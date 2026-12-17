"""Generate Task 6 tables, figures and report from measured frozen experiments."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import phase2_supervised as exp
from src.inference.application import candidates
from src.utils.config import PROJECT_ROOT

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build():
    report_dir = PROJECT_ROOT / "reports/phase2"
    assets = report_dir / "assets"
    final = json.loads((exp.ROOT / "final_test.json").read_text())
    deployment = json.loads((exp.ROOT / "deployment.json").read_text())
    names = ["logistic_classification_original", "logistic_classification_pca", "logistic_classification_lda",
             "xgboost_classification_original", "xgboost_classification_pca"]
    experiments = [json.loads((exp.ROOT / f"{name}_frozen.json").read_text()) for name in names]
    selected = [m["variants"][m["selected"]] for m in experiments]
    labels = ["Logistic\noriginal", "Logistic\nPCA", "Logistic\nLDA", "XGBoost\noriginal", "XGBoost\nPCA"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    x = np.arange(len(labels))
    axes[0].bar(x - .18, [i["cv"]["F1"]["mean"] for i in selected], .36, label="Training CV mean")
    axes[0].bar(x + .18, [i["validation"]["F1"] for i in selected], .36, label="Validation")
    axes[0].set(xticks=x, xticklabels=labels, ylabel="Cancellation F1", ylim=(0, 1), title="Representations on the same rows/folds")
    axes[0].legend()
    for meta in (experiments[1], experiments[4]):
        model = exp.load_model(meta)
        projection = model.named_steps["projection"]
        axes[1].plot(np.arange(1, len(projection.explained_variance_ratio_) + 1),
                     np.cumsum(projection.explained_variance_ratio_), label=meta["family"].title())
    axes[1].set(xlabel="Retained components", ylabel="Cumulative explained variance", title="PCA fitted on training rows only", ylim=(0, 1))
    axes[1].axhline(.90, linestyle="--", color="grey", linewidth=.8)
    axes[1].axhline(.95, linestyle=":", color="grey", linewidth=.8)
    axes[1].legend()
    fig.savefig(assets / "task_6_pca_comparison.png", dpi=160)
    plt.close(fig)
    lines = ["# Task 6: PCA + Application", "", "**Owner: Rodina Mohamed | ID: 23P0191 | GitHub: Rodina761**", "",
             "### Objective and implementation", "",
             "Provide two supervised original-versus-PCA comparisons (Logistic Regression and XGBoost cancellation "
             "classification), a Logistic Regression original/PCA/LDA comparison, and an end-to-end CLI. "
             "src/evaluation/phase2_supervised.py provides the shared experiment framework; "
             "src/inference/application.py integrates the team's measured model and clustering results. "
             "The Logistic Regression/LDA experiments here are reproducible Task 6 reference experiments for the "
             "cross-task comparison; they do not claim that another member completed Task 4.", "",
             "### PCA/LDA protocol", "",
             "All representations use the same 20 raw classification inputs, eligible H2 population, 55,254 training "
             "rows, 11,841 validation rows, 11,841 test rows and five stratified training folds (seed 42). "
             "Country grouping, imputation and one-hot encoding precede StandardScaler and PCA/LDA. "
             "Every learned step is inside the pipeline and is refitted in each training CV fold. "
             "PCA uses full SVD; training CV chooses a 90% or 95% explained-variance target. The number of components "
             "is learned independently within folds and from full training rows on refit. The standardized one-hot "
             "representation contains redundant dummy variables, so variance retention is not a guarantee of prediction quality.", "",
             "Logistic Regression searches C in {0.1, 1, 10} separately for original, PCA and LDA representations, "
             "max_iter=3000, with default L2 regularization and no class weighting. PCA searches both variance targets "
             "and C (six candidates); original/LDA search three candidates each. Logistic baselines use C=1, with "
             "95% variance for PCA. Binary LDA retains at most classes-1 = one discriminant component and is supervised, "
             "so labels supplied to LDA come only from the fitting fold. All choices maximize mean training CV F1.", "",
             "For XGBoost the original selected hyperparameters from Task 3 are fixed while comparing original features "
             "with PCA; the PCA search varies only the two variance targets. This controlled comparison isolates the "
             "representation effect and is not a joint retuning of all XGBoost hyperparameters for PCA. "
             "The PCA baseline is 95% variance. All classifiers keep their default 0.5 decision threshold.", "",
             "| Model | Representation | Version | Components | Variance | CV F1 | Validation F1 | Final F1 | ROC-AUC (validation) |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for meta, info in zip(experiments, selected):
        row = next(r for r in final["results"] if r["name"] == meta["name"] and r["version"] == meta["selected"])
        components = info.get("components", "Original")
        variance = f"{info['explained_variance']:.4f}" if "explained_variance" in info else "N/A"
        lines.append(f"| {meta['family']} | {meta['representation']} | {meta['selected']} | {components} | {variance} | "
                     f"{info['cv']['F1']['mean']:.4f} | {info['validation']['F1']:.4f} | {row['F1']:.4f} | {info['validation']['ROC_AUC']:.4f} |")
    lines += ["", "PCA reduces the full-training encoded feature count from 61 to 41 components for selected Logistic "
              "Regression (90.92% variance), and to 45 for selected XGBoost PCA (95.55%). LDA reduces it to one "
              "discriminant dimension. Both PCA models have lower CV F1 than their original-feature counterparts; "
              "compression is not beneficial for this particular predictive comparison. Original Logistic Regression "
              "also outperforms LDA. XGBoost's axis-aligned trees can lose useful splits when PCA rotates the feature space.", "",
              "![PCA representation comparison and retained variance](assets/task_6_pca_comparison.png)", "",
              "Figure T6.1. Same-split training CV and validation F1, and cumulative variance of the fitted PCA transforms. "
              "Curves stop at the retained dimensions; final test results did not choose the representation.", "",
              "### Hyperparameters and timings", "",
              "| Experiment | Selected parameters | Baseline fit (s) | Tuned refit (s) | Search total (s) |", "| --- | --- | ---: | ---: | ---: |"]
    for meta in experiments:
        info = meta["variants"]["tuned"]
        lines.append(f"| {meta['family']} / {meta['representation']} | {json.dumps(info['parameters'])} | "
                     f"{meta['variants']['baseline']['fit_seconds']:.3f} | {info['fit_seconds']:.3f} | {meta['search_seconds']:.2f} |")
    lines += ["", "Full baseline and tuned accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion counts, fold scores "
              "and final-test rows are saved in outputs/task3_6/. Search time includes folds and refit; fit time includes "
              "preprocessing, scaling and the projection. Times are measured on this machine with four compute threads "
              "and are not portable speed benchmarks.", "",
              "### Application workflow", "",
              "| Capability | Command | Result |", "| --- | --- | --- |",
              "| Dataset information and analysis | python main.py analyze | Counts, missing values, types, numeric summaries, targets and limitations |",
              "| Train/tune Tasks 3/6 | python main.py phase2 develop --suite all | Initial baseline and searched experiments; preserves frozen runs |",
              "| Load/rebuild saved pipelines | python main.py phase2 rebuild | Rebuilds recorded parameters on training rows, without search/test scoring |",
              "| Model comparisons/evaluation | python main.py compare | All baseline/tuned CV candidates, frozen selection and final evaluation |",
              "| Hyperparameter results | python main.py tuning | Tasks 1/2/3/5/6 saved supervised and clustering search tables |",
              "| Booking input schema | python main.py schema --example | Complete JSON booking input |",
              "| ADR prediction | python main.py predict --task regression --input examples/phase2_bookings.json | Saved selected regressor estimates ADR |",
              "| Cancellation prediction | python main.py predict --task classification --input examples/phase2_bookings.json | Saved selected classifier gives label/probability |",
              "| Clustering analysis | python main.py cluster-view | K-Means, DBSCAN and Agglomerative comparisons and profiles |",
              "| Live demo | python main.py demo | Both selected pipelines predict three example bookings |", "",
              "Omit --input on predict to paste booking JSON at the terminal. New bookings use the same required raw "
              "schema as Task 3. Missing columns, negative/nonfinite/non-numeric numeric values, Adults <= 0, and "
              "Undefined market/channel values are rejected. JSON null is imputed; extra fields are ignored and unseen "
              "categories are supported. Regression is an estimate of ADR, not a guaranteed quote. P_canceled is a "
              "model probability, not an established calibrated risk estimate.", "",
              "Historical DBSCAN/Agglomerative cluster profiles are inspectable without retraining. These algorithms "
              "do not supply a general unseen-booking predict interface. K-Means can assign a new booking through "
              "the existing Task 1 artifact interface. Training Task 1 and clustering components remains accessible "
              "through their existing commands; see their handover sections. Prediction never automatically trains "
              "or searches when an artifact is missing: it reports the explicit rebuild command instead.", "",
              "### Deployed model selection", "",
              deployment["rule"], "Selection covers Linear Regression, scaled/unscaled KNN and XGBoost for ADR, and "
              "Decision Tree, XGBoost and Logistic Regression (including the projection variants) for cancellation. "
              "The Task 6 application selection uses CV across families; Task 5's own baseline/tuned handover used "
              "validation F1, so the rules are recorded separately. Search CV is not nested. All candidate sources "
              "are hashed and the deployment manifest is frozen before this final evaluation.", "",
              "| Task | Selected model | Version | CV selection score | Final test |", "| --- | --- | --- | ---: | --- |"]
    for task, choice in deployment["models"].items():
        row = next(r for r in final["results"] if r["name"] == choice["name"] and r["version"] == choice["version"])
        score = f"MAE {row['MAE']:.4f}; RMSE {row['RMSE']:.4f}; R2 {row['R2']:.4f}" if task == "regression" else f"F1 {row['F1']:.4f}; ROC-AUC {row['ROC_AUC']:.4f}"
        lines.append(f"| {task} | {choice['name']} | {choice['version']} | {choice['cv_mean']:.4f} | {score} |")
    lines += ["", "The scaled KNN selection reproduces Task 2's scaling/search settings; its selected pipeline is rebuilt "
              "on the same training rows without rerunning the search. Its final-test row is the Task 6 application "
              "evaluation, distinct from Task 2's earlier unscaled KNN test scores. Final XGBoost Task 3 rows are reused "
              "from the existing ledger instead of rescoring them. Repeated final-test commands return saved results.", "",
              "### Leakage, limitations and checks", "",
              "All supervised transformations and search steps fit only training folds. Model selection does not "
              "use final-test results. Nonetheless, previous team experiments used these holdouts, and exact/related "
              "bookings cross the random splits, so the final scores are descriptive rather than newly blind estimates. "
              "The raw input feature policy is inherited from booking.py and Task 3. Snapshot-time uncertainty remains "
              "for special requests, parking and guest/history attributes. PCA does not remove leakage automatically; "
              "LDA must not be fitted using validation/test labels. Clustering comparisons are descriptive: samples, "
              "transformations, distance metrics and noise exclusion differ across algorithms and cannot support an "
              "unqualified ranking by Silhouette alone.", "",
              "Automated checks cover holdout isolation during PCA/XGBoost development, frozen artifact integrity, "
              "idempotent final evaluation, rebuilding without searches, and saved inference without fitting. "
              "The CLI demo uses genuine saved model predictions. Source hash checks accept LF/CRLF line-ending "
              "differences, and reject changed values. Training artifacts stay local, excluded from Git.", "",
              "### Reproduce and integrate", "", "```bash", "python -m pip install -r requirements-phase2.txt",
              "python main.py phase2 rebuild", "python main.py analyze", "python main.py compare",
              "python main.py tuning --name xgboost_regression_original", "python main.py cluster-view",
              "python main.py demo", "python -m pytest -q", "```", "",
              "For initial experiments before frozen results exist: run python main.py phase2 develop --suite all, "
              "then python main.py select-models, python main.py phase2 rebuild, and python main.py phase2 final-test. "
              "A fresh clone uses the committed experiment/selection ledgers and rebuilds artifacts; it does not "
              "retune against already-scored holdouts. All model parameters, library versions and split hashes are "
              "recorded in the frozen metadata. The application can be used through --help without opening a notebook.", "",
              "Contribution: Rodina implemented and ran the PCA/reference-LDA comparisons, integrated the CLI, froze "
              "model selection, added input/provenance checks and tests, and generated the report/figures. The application "
              "reuses Menna's Linear Regression/K-Means, Mohamed Tamer's KNN/DBSCAN, the Task 5 Decision Tree/hierarchical "
              "handover, and the shared preprocessing policy. Final report assembly and Task 4's owner section remain "
              "team work; no final submission archive is created here.", ""]
    section = "\n".join(lines)
    (report_dir / "TASK6_HANDOVER.md").write_text(section)
    combined = report_dir / "FINAL_REPORT.md"
    text = combined.read_text()
    start, end = text.index("# Task 6:"), text.index("# Combined comparison")
    combined.write_text(text[:start] + section + "\n" + text[end:])


if __name__ == "__main__":
    build()
