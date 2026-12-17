# City Hotel Booking Demand — CSE382 ML Project (Fall 2026)

An end-to-end machine learning system on the **City Hotel (H2)** booking dataset covering:

- **Task A – Regression:** predict `ADR` (Average Daily Rate)
- **Task B – Classification:** predict `IsCanceled`
- **Task C – Clustering:** unsupervised booking/customer segments
- PCA / LDA experiments, hyperparameter tuning, saved inference artifacts, and a CLI/GUI application

## Phase 2 guide and report

- [Task responsibilities and deadlines](PHASE_2_README.md)
- [Editable report and direct PDF export](reports/phase2/README.md)


## Dataset

`data/raw/H2.csv`: 79,330 bookings × 31 variables, arrivals between 2015-07-01 and 2017-08-31.

- Source: Nuno Antonio, Ana de Almeida, Luis Nunes. "Hotel booking demand datasets." *Data in Brief* 22 (2019) 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
- Mirror used: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv

**Column names:** the code uses the original source labels (e.g. `LeadTime`, `ADR`). If any module renames them, document the mapping here.

## Setup

**New to Git/GitHub? Follow the step-by-step guide in [CONTRIBUTING.md](CONTRIBUTING.md).**

Use **Python 3.12**. The pinned versions below do not install on Python 3.11.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt -c constraints-py312.txt
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-py312.txt
```

If PowerShell blocks the activation, write `.venv\Scripts\python` instead of `python` in every command.

`requirements.txt` gives only minimum versions, so on its own it installs the newest releases.
`constraints-py312.txt` fixes the exact tested versions, including scikit-learn 1.9.1. The saved Task 5
models do not load in scikit-learn 1.10.0.

The PDF report export needs a few optional packages; see [how to install them](reports/phase2/README.md#export-directly-to-pdf).

## Project structure

```
config.yaml          shared settings (seed, paths, split, per-task features)
data/raw/            H2.csv (tracked)
data/processed/      derived data (git-ignored)
src/
  data/              data loading
  preprocessing/     imputation, encoding, scaling pipelines
  features/          task-specific feature selection / engineering
  regression/        ADR models
  classification/    IsCanceled models
  clustering/        clustering algorithms + interpretation
  dimensionality/    PCA / LDA
  tuning/            hyperparameter search
  evaluation/        metrics, comparison tables, plots
  inference/         load saved artifacts, predict new bookings
  utils/             shared helpers
artifacts/           fitted pipelines/models (git-ignored, regenerate locally)
outputs/figures/     EDA + result figures
outputs/tables/      comparison tables
notebooks/           exploration only (not the main solution)
reports/             milestone + final reports
tests/
```

## Run commands

### Phase 2 Task 1: Linear Regression + K-Means

From the repository root after installing requirements.txt:

```powershell
.\.venv\Scripts\python.exe main.py task1 --run-dir outputs/task1_reproduction
.\.venv\Scripts\python.exe main.py task1 --component final-test --run-dir outputs/task1_reproduction
.\.venv\Scripts\python.exe main.py predict --task regression --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
.\.venv\Scripts\python.exe main.py predict --task clustering --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
```

The second command is a final holdout measurement after selection is frozen; do
not tune using its results. A separate run directory preserves the published
results. See [Task 1 handover](reports/phase2/TASK1_HANDOVER.md) for schemas,
saved artifacts, limitations and report export. The package uses the existing
reusable team protocol; feature timing and duplicate overlap remain limitations.

XGBoost baselines (from the repository root, after activating the environment):

```bash
python main.py train --task regression --model xgboost
python main.py train --task classification --model xgboost
python -m pytest -q
```

These commands use the team's data/configuration helpers and the seed/split
settings in `config.yaml`. The existing KNN feature settings are preserved.
XGBoost preprocessing is adapted from the current teammate V2 notebook, with
country grouping, imputation and encoding fitted on training data only.
No hyperparameter search or final test evaluation is performed.

Results are saved under `outputs/xgb_*`; fitted pipelines are generated under
`artifacts/` and are excluded from Git and the submission ZIP. Use `--data`,
`--outputs` and `--artifacts` to override paths.

- [XGBoost contribution report](reports/xgboost_milestone1.md)
- [Generated metrics summary](outputs/xgb_baseline_summary.md)
- [Tonight's submission checklist](reports/submission_checklist.md)

KNN and XGBoost currently have different feature sets, populations and split
policies. Their preliminary scores must not be used as a controlled model ranking.
Source attributes are generally pre-arrival snapshots rather than verified
booking-creation histories; the report documents this timing limitation.

KNN regression baseline (PowerShell, from the repository root):

```powershell
.\.venv\Scripts\python.exe -m src.regression.knn_baseline
```

Reports validation MAE, RMSE and R2 alongside a training-mean reference. The final
test set is reserved. Settings are in `config.yaml`; assumptions, leakage notes,
split policy and output descriptions are in
[KNN baseline notes](reports/knn_baseline_notes.md).
The complete multi-task application remains to be implemented.

Training-only data-quality audit (no retraining or record removal):

```powershell
.\.venv\Scripts\python.exe -m src.data.audit_regression
```

Writes `outputs/tables/regression_training_audit.csv` and
`outputs/tables/regression_training_missing.csv`. The KNN notes document the
decisions and the source's pre-arrival snapshot timing limitation.

Plot saved KNN validation predictions and the training ADR distribution:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.plot_knn
```

Writes `outputs/figures/knn_training_adr.png`,
`outputs/figures/knn_validation_diagnostics.png` and
`outputs/tables/knn_error_summary.json`. Run the baseline first. Plotting does not
retrain the model or evaluate the reserved test set.

Decision Tree classification and Agglomerative clustering baselines:

```bash
python main.py train --task classification --model decision_tree
python main.py cluster --algorithm agglomerative
```

The Decision Tree is an untuned `DecisionTreeClassifier` (scikit-learn defaults,
`random_state` 42) behind the shared `build_preprocessor("classification")`, so it
uses the same inputs, leakage exclusions, stratified 70/15/15 split and
training-only five-fold CV as XGBoost. It runs through the same runner and saves
`outputs/decision_tree_classification_*`. The reserved test rows are never
predicted or scored. Its split file is regenerated locally and git-ignored,
because it is byte-identical to `outputs/xgb_classification_splits.csv`.

Agglomerative clustering uses the team's `load_h2()` eligible rows (duplicates
retained) and clusters a seeded 8,000-booking sample on LeadTime,
StaysInWeekendNights, StaysInWeekNights, Adults and ADR. The default command fits
only the untuned baseline in `config.yaml` (Ward, Euclidean, k=3) and writes
`outputs/tables/agglomerative_*` and `outputs/figures/agglomerative_*`.
`--search` (parameter grid with unsupervised selection) and `--stability`
(ARI across seeded resamples) are optional extensions, not the Milestone 1
baseline. The command uses `--data`, `--outputs` and `--artifacts` like `train`.

Limitations:

- `AgglomerativeClustering` cannot assign unseen bookings. The fitted
  preprocessor and the sample's labels are saved under `artifacts/`, and the
  metadata records `predict_supported: false`.
- ADR is a descriptive clustering input, but it is computed from lodging
  transactions, so it is not a verified booking-time value.
- DBSCAN uses a different feature set and population, so its metrics must not be
  ranked against Agglomerative.

Details and results: [Decision Tree and Agglomerative report](reports/decision_tree_agglomerative_milestone1.md).

Phase 2 Task 5 (Decision Tree and Agglomerative). On a fresh clone, restore the fitted files, which are not in Git:

```bash
python -m src.classification.decision_tree_phase2 --rebuild-artifacts
```

The Decision Tree is a **retrospective classification experiment, not a reliable predictor of future cancellations**:

- 98.3% of cancellations in the training and validation rows were already recorded by the day before arrival.
- On validation bookings still undecided then, the selected model's precision is 7%.
- It depends on `Country`, whose value at booking creation is not established by the dataset. With `Country`
  unknown, validation F1 falls from 0.789 to 0.485. Do not use it for live predictions on new bookings.

See the [Task 5 handover](reports/phase2/TASK5_HANDOVER.md) and the Task 5 section of the
[Phase 2 report](reports/phase2/FINAL_REPORT.md).

## Milestones

| Milestone | Deadline | Scope |
|-----------|----------|-------|
| 1 | Thu 5 Nov 2026 | EDA, preprocessing pipelines, leakage analysis, one untuned model per task, progress report |
| 2 | Fri 11 Dec 2026 | All models + tuning, PCA/LDA, final app, final report |
| Discussion | 18–24 Dec 2026 | Live demo + individual discussion |

## Submission version

Before creating the final team submission ZIP, record its approved source commit:

```bash
git rev-parse HEAD
```

Include that exact SHA and this repository URL in the README inside the submission
ZIP. The contribution branch is still under review; its current HEAD must not be
presented as an already approved team submission. See the submission checklist.
# Phase 2 Task 3: tuned XGBoost

Rodina Mohamed (23P0191, [Rodina761](https://github.com/Rodina761)) implemented
the Phase 2 XGBoost experiments and saved-pipeline handover.

Use Python 3.12 in a virtual environment, from the repository root:

```bash
python -m pip install -r requirements-phase2.txt
python -m src.evaluation.phase2_supervised rebuild
python -m src.inference.xgboost_phase2 --task regression --input examples/task1_bookings.json
python -m src.inference.xgboost_phase2 --task classification --input examples/task1_bookings.json
python -m pytest -q
```

Frozen results are committed under `outputs/task3_6/`; fitted pipelines are
generated locally and excluded from Git. `rebuild` fits the recorded parameters
on training rows, checks validation metrics, and saves the pipelines. It does
not search or score the test set. Inference loads saved pipelines without
training. The JSON input example contains every required raw input; use `null`
for unknown values.

```bash
# Initial development only; existing frozen experiments are preserved.
python -m src.evaluation.phase2_supervised develop --suite task3
# Explicit final evaluation; repeated calls return the saved ledger.
python -m src.evaluation.phase2_supervised final-test --suite task3
```

Both tasks use the team's saved 70/15/15 source-row assignments and training-only
five-fold CV. Selection uses CV MAE (ADR) and CV F1 (cancellation), before final
test evaluation. These random splits share duplicate/related bookings, and
other team experiments already inspected the holdouts. Results describe an
exploratory pre-arrival snapshot; they are not verified booking-time forecasts.

See [Task 3 results, search settings, timings, leakage audit and reproduction](reports/phase2/TASK3_HANDOVER.md).

## Phase 2 Task 6: PCA comparisons and application

This CLI uses saved preprocessing/model pipelines for predictions. From a fresh
clone, generate them once; starting the application never trains automatically.

```bash
python -m pip install -r requirements-phase2.txt
python main.py phase2 rebuild
python main.py analyze
python main.py compare
python main.py tuning
python main.py cluster-view
python main.py schema --example
python main.py demo
python main.py predict --task regression --input examples/phase2_bookings.json
python main.py predict --task classification --input examples/phase2_bookings.json
```

Omit `--input` to paste booking JSON interactively. For a specific experimental
pipeline use `--model xgboost`, or for classification `--model logistic`,
`logistic_pca`, `logistic_lda` or `xgboost_pca`. `--model linear` preserves the
Task 1 saved-artifact interface. Clustering summaries include K-Means, DBSCAN
and Agglomerative comparisons/profiles; density/hierarchical results describe
historical bookings and do not imply unseen-booking predictions.

The frozen application selects scaled KNN for ADR by mean training CV MAE and
original-feature tuned XGBoost for cancellation by mean training CV F1. It
compares all three supervised model families per task, including original/PCA
Logistic Regression and XGBoost and a reference Logistic Regression/LDA run.
PCA reduces dimensions but did not improve CV F1 in these experiments. Final
test results are reported separately and did not choose the deployed models.

For an initial development run before frozen results exist:

```bash
python main.py phase2 develop --suite all
python main.py select-models
python main.py phase2 rebuild
python main.py phase2 final-test
```

Committed runs are preserved. `phase2 rebuild` restores missing pipelines from
frozen settings, without searching or rescoring test rows. `phase2 final-test`
returns its saved ledger on repeat calls. See [Task 6 methodology, PCA/LDA
results, model selection, CLI commands and limitations](reports/phase2/TASK6_HANDOVER.md).

Rodina implemented Tasks 3 and 6 on separate branches/PRs. Task 6 depends on
Task 3's reusable experiment framework. The combined report still needs Task 4
and shared team sections completed before a final submission is assembled.
