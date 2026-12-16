# Task 1 application handover

Owner: Menna Hatem (`mennahatem1306-sys`). This package is Linear Regression + K-Means, not the complete team's application.

## Reproduction

From the repository root, use Python 3.12 and a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py task1 --run-dir outputs/task1_reproduction
```

This runs baseline/CV/tuning/validation and K-Means optimization. It fits all learned regression preprocessing inside each training fold. The default published run in outputs/task1 is frozen; use a different directory to preserve it. No trained model files are included in Git or the submission ZIP, so regenerate before inference on a fresh copy.

After accepting the declared settings, perform the final measurement:

```powershell
.\.venv\Scripts\python.exe main.py task1 --component final-test --run-dir outputs/task1_reproduction
```

This checks data, split and model hashes and scores the two frozen regression versions. It never selects a model using those scores; the selected version is already in linear_frozen_selection.json. Repeating the command returns the saved ledger. Development refuses to overwrite a run with final results. Do not use this holdout to choose revised settings. Previous team-wide holdout use is not verifiable from the files.

## Application interface

```python
from src.inference.task1 import predict_bookings

result = predict_bookings(list_of_booking_dicts, task="regression")
segments = predict_bookings(list_of_booking_dicts, task="clustering")
```

Default inference loads metadata from outputs/task1/tables and models from artifacts/task1. For reproduction runs, pass --run-dir to the CLI, or set CSE382_TASK1_RUN_DIR to the same run directory before calling the Python function. Its artifacts are in artifacts/<run-directory-name>. Use distinct directory names for separate experiments so artifact paths do not collide. Paths are resolved against the repository root. Do not load untrusted joblib files.

CLI examples:

```powershell
.\.venv\Scripts\python.exe main.py predict --task regression --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
.\.venv\Scripts\python.exe main.py predict --task clustering --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
```

Outputs are dictionaries with task, artifact filename, and predictions: a list of floats (ADR) or integers (cluster IDs). Inference only loads and predicts; it does not fit. The supplied three example bookings come from validation inputs and contain no target or final-status columns. Exact observed outputs for the published run are in outputs/task1/tables/saved_artifact_smoke_test.json.

## Raw input schema

All required keys must be present; null indicates unknown. Extra keys are ignored. Numeric fields accept numerical values, reject negative/infinite values, and are converted explicitly; missing values use the fitted pipeline's rules. Inputs with recorded Adults <= 0 are rejected because they are outside the training population. The application should not offer Undefined market/channel selections because they were excluded from training.

| Required numerical inputs for regression | Required category strings for regression |
| --- | --- |
| LeadTime | ArrivalDateMonth |
| StaysInWeekendNights | Meal |
| StaysInWeekNights | Country |
| Adults | MarketSegment |
| Children | DistributionChannel |
| Babies | ReservedRoomType |
| IsRepeatedGuest (0/1) | Agent (string ID or null) |
| PreviousCancellations | Company (string ID or null) |
| PreviousBookingsNotCanceled | CustomerType |
| RequiredCarParkingSpaces | |
| TotalOfSpecialRequests | |

Only LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Children and Babies are required for clustering. All six are numeric. Output ADR is average daily accommodation rate, not total stay price; currency has not been asserted. Linear predictions are unbounded and may be negative; no clipping was selected or hidden. The app should display the limitation rather than silently change model output. Cluster IDs are arbitrary and must be interpreted with the matching saved profiles.

## Artifacts and results

- artifacts/task1/linear_baseline.joblib and linear_tuned.joblib contain all fitted feature engineering, encoding/scaling and the model. Use the version named in linear_frozen_selection.json for this package's regression inference; team-wide deployment selection is still separate.
- artifacts/task1/kmeans_baseline.joblib and kmeans_optimized.joblib contain imputation, scaling and centroids.
- artifacts/task1/kmeans_visualization_pca.joblib is for descriptive plotting only.
- outputs/task1/tables contains search grids, fold metrics, baseline/tuned metrics, final-test ledger, saved split/metric sample IDs, profiles, labels and provenance.
- reports/phase2/TASK1_REPORT.md is the standalone report. Task 1 is also filled in FINAL_REPORT.md; other owners' sections remain theirs.

Full-data K-Means was fitted on 78,936 eligible rows. Silhouette uses a fixed 2,000-row sample; Davies-Bouldin and profiles use the full population. PCA is only a plot and retains about 40% of standardized variance. No outcomes or ADR enter K-Means fitting or parameter selection.

## Review items for the team

The existing reusable policy was adopted and its regression splits/CV match the committed XGBoost assignments exactly, but team confirmation of the Phase 2 agreement was not available. Duplicates are retained and cross partitions; the saved overlap counts must accompany comparisons. The supplied fields do not reconstruct booking-time histories. Confirm prediction/analysis timing, eligibility rules and feature availability before claiming operational performance. Never rank these results directly against the earlier KNN baseline's different population/splits.

For a PDF of Task 1 only:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-report.txt
.\.venv\Scripts\python.exe -m scripts.build_task1_report
.\.venv\Scripts\python.exe scripts/export_phase2_report.py --source reports/phase2/TASK1_REPORT.md --output output/pdf/Task1_Linear_Regression_KMeans.pdf
```

The builder updates only Task 1 and Menna's cover entry. Review before regenerating if Task 1 was manually edited later. The full report's other sections are not completed by this package. Final member IDs and submitted commit SHA must be completed by the team.
