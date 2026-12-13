# Task 5 application handover (Decision Tree + Agglomerative)

**Owner:** Seifallah Magdy (`seifallahmagdy`). This is the interface contract for the Task 6 application. Everything is in `src/inference/task5.py`, loads saved files only, and never trains.

> **The Decision Tree is a retrospective classification experiment, not a reliable predictor of future cancellations.** Do not present it as a live booking-creation prediction. The limits are in [What the model can and cannot claim](#what-the-model-can-and-cannot-claim).

| Function | Purpose |
|---|---|
| `predict_cancellation(records, variant=None, root=None)` | Retrospective classification of the given booking records (cancelled or not) |
| `validate_bookings(records)` | The same input checks without predicting; returns a DataFrame |
| `load_decision_tree(variant=None, root=None)` | `(fitted pipeline, {"variant", "selected", "threshold"})` |
| `load_agglomerative_results(root=None)` | Saved clustering results |
| `Task5ArtifactError` | Raised when a saved file is missing, altered or incompatible (subclass of `FileNotFoundError`) |

`variant` is `None` (the frozen selection: **baseline**), `"baseline"` or `"tuned"`. Leave `root` unset.

## Set up a fresh clone

Use **Python 3.12**. These are the same steps as in the root `README.md`, run from the repository root (Windows PowerShell; on macOS or Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate`):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt -c constraints-py312.txt
python -m src.classification.decision_tree_phase2 --rebuild-artifacts
```

If PowerShell blocks the activation, write `.venv\Scripts\python` instead of `python` in every command. Only for the PDF report export, also run `python -m pip install -r requirements-report.txt -c constraints-py312.txt`.

**Why the constraints file is required:**

- `requirements.txt` gives only minimum versions (`scikit-learn>=1.5`). On its own it installs the newest releases, currently scikit-learn 1.10.0.
- The saved pipelines were written by scikit-learn 1.9.1 and do not load in 1.10.0. `load_decision_tree()` then raises `Task5ArtifactError`.
- `constraints-py312.txt` fixes every package to the version that passed the tests, so each teammate gets the same environment. It installs nothing by itself, so always use it together with `-r requirements.txt`.
- Python 3.11 cannot be used: the pinned NumPy, SciPy and XGBoost need Python 3.12 or later.

The last command restores the fitted files, which are not in Git. It usually takes under a minute:

| File in `artifacts/task5/` | Content | Saved only if |
|---|---|---|
| `task_5_decision_tree_baseline.joblib` | Frozen selection: preprocessing + Decision Tree | recorded validation metrics are reproduced |
| `task_5_decision_tree_tuned.joblib` | Tuned reference pipeline | recorded validation metrics are reproduced |
| `task_5_decision_tree_rebuilt.json` | Hashes of the two rebuilt files | the two files above were saved |
| `task_5_agglomerative_preprocessor.joblib` | Clustering imputer, log1p and scaler | all 8,000 `source_row` values and cluster labels are reproduced |

It runs no search, selects nothing, never scores the test split and writes no result table. Existing files are kept, never replaced. On a fresh clone (13 December 2026, Python 3.12.15) the rebuilt pipelines gave exactly the same predictions as the originals on all 11,841 validation rows. The file hashes differ from the originals because those were written by Python 3.14; the loader accepts both. `load_agglomerative_results()` works without it, because its files are part of `outputs/task5/`.

## Decision Tree: retrospective cancellation classification

```python
from src.inference.task5 import predict_cancellation, Task5ArtifactError
response = predict_cancellation([booking_dict, ...])
```

**Input:** one dict, or a list of dicts (not a DataFrame). All 20 keys are required, extra keys are ignored, and `None` means unknown.

| Key | Type | Rule |
|---|---|---|
| LeadTime, StaysInWeekendNights, StaysInWeekNights, Children, Babies, PreviousCancellations, PreviousBookingsNotCanceled, RequiredCarParkingSpaces, TotalOfSpecialRequests | number or `None` | finite, ≥ 0 |
| Adults | number or `None` | > 0 |
| IsRepeatedGuest | 0, 1 or `None` | only ≥ 0 is checked, so use a yes/no control |
| ArrivalDateMonth | string or `None` | full English name, e.g. `"July"` |
| Meal | string or `None` | `BB`, `FB`, `HB`, `SC` |
| MarketSegment | string or `None` | `Aviation`, `Complementary`, `Corporate`, `Direct`, `Groups`, `Offline TA/TO`, `Online TA` |
| DistributionChannel | string or `None` | `Corporate`, `Direct`, `GDS`, `TA/TO` |
| ReservedRoomType | string or `None` | `A`, `B`, `C`, `D`, `E`, `F`, `G` |
| CustomerType | string or `None` | `Contract`, `Group`, `Transient`, `Transient-Party` |
| Country | string or `None` | three-letter code, e.g. `"PRT"` |
| Agent, Company | ID as string or number, or `None` | `None` means no agent or company |

**Output** (JSON-serialisable, predictions in input order):

```json
{"task": "classification", "target": "IsCanceled", "model": "decision_tree", "variant": "baseline",
 "threshold": 0.5, "positive_class": "1 = canceled",
 "predictions": [{"IsCanceled_pred": 1, "P_canceled": 1.0}]}
```

`IsCanceled_pred` is 1 when `P_canceled > threshold`.

**Errors to catch:** `ValueError` for invalid input (missing keys, non-numeric, infinite or negative numbers, Adults ≤ 0, an empty list, an unknown `variant`), and `Task5ArtifactError` for file or version problems. Both messages can be shown to the user.

**What the application must handle:**

- **Offer fixed choices for categories.** A misspelled or unknown category (`"july"`, `7`) is *not* rejected. It is treated as unseen, which silently changes the prediction. Do not offer `Undefined` or Adults = 0.
- **An empty form field is not `None`.** Send `None` for unknown numbers; an empty string is rejected.
- **Probabilities of the selected model are almost always 0 or 1,** because it is an unpruned tree. Do not present `P_canceled` as a confidence level. `variant="tuned"` gives graded values, but it is not the frozen selection, so label it if you show it.
- **Require `Country`.** Block the prediction or show a clear warning when it is unknown. Filling it in does not turn the result into a live forecast.
- **Label the result.** Suggested text: "Retrospective classification of a historical booking record. Not a forecast of whether a new booking will be cancelled."

### What the model can and cannot claim

| Question | Evidence |
|---|---|
| Can it predict at booking creation? | **No.** The dataset does not document any input value as of booking creation. |
| Can it predict one day before arrival? | **No.** 98.3% of cancellations (26,814 of 27,271 in the training and validation rows) were already recorded by then. |
| How does it do on bookings still undecided on that day? | **Poorly.** Precision is 7% and F1 is 0.118 on 6,660 validation bookings. About 93 of every 100 bookings it flags ended as neither a cancellation nor a no-show. |
| Does it work without `Country`? | **No.** Validation F1 falls from 0.789 to 0.485. |
| Is `Country` known for a new booking? | **Not established.** The dataset paper warns that hotels commonly do not know the correct nationality until check-in. |
| Would a model trained without `Country` be better? | It reached F1 0.761 in an exploratory refit. That model was not selected, saved or tested, and it has the same prediction-time limits, so none is provided. |

What it can claim: on held-out completed records, it separates cancelled from not cancelled bookings with test F1 0.792. See "Prediction point" in the Task 5 section of `FINAL_REPORT.md`.

## Agglomerative: saved results (no unseen-booking prediction)

```python
from src.inference.task5 import load_agglomerative_results
results = load_agglomerative_results()
```

| Key | Type | Content |
|---|---|---|
| `labels` | DataFrame, 8,000 rows, index `source_row` | `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `baseline_cluster`, `optimized_cluster` |
| `profiles` | DataFrame, 7 rows, index `cluster` | `configuration`, `bookings`, `share`, `<input>_mean`/`_median`, `ADR_mean`, `IsRepeatedGuest_mean`, `TotalOfSpecialRequests_mean`, `<category>_top`/`_top_share` for MarketSegment, CustomerType, DepositType and Meal, `IsCanceled_rate_posthoc` |
| `comparison` | DataFrame, 2 rows | `configuration`, `n_clusters`, `linkage`, `metric`, `silhouette_fit_metric`, `silhouette_euclidean`, `davies_bouldin`, `min_cluster_fraction`, `sizes`, `fit_seconds`, `stability_ari_mean`/`_median`/`_min` |
| `search` | DataFrame, 90 rows | `n_clusters`, `linkage`, `metric`, `fit_seconds`, `silhouette` (Euclidean), `silhouette_fit_metric`, `davies_bouldin`, `min_cluster_fraction`, `note` |
| `baseline`, `optimized` | dict | `params`, `sizes`, `fractions`, metrics, `fit_seconds`, `stability_summary` |
| `stability` | dict with `baseline`, `optimized` | `runs`, `summary` (`mean`, `median`, `min`, `max`, `std`), `per_run` (`run`, `seed`, `sample_fingerprint`, `n_shared`, `ari`) |
| `metadata` | dict | features, preprocessing, population, sample, configurations, metric notes |
| `figures` | dict of name → path | `cluster_sizes`, `dendrogram`, `pca_2d`, `search_silhouette`, `metrics_comparison` |
| `predict_supported` | bool | always `False` |
| `note` | str | limitation text for display |

- **These are historical assignments of the 8,000 sampled bookings.** `AgglomerativeClustering` has no `predict`, and none is provided. Show these results; do not assign new bookings to clusters.
- **Do not show `silhouette_fit_metric` as baseline vs optimized.** The two values use different distances. For a comparison, read `outputs/task5/tables/task_5_agglomerative_reference_distances.csv` (`configuration`, `reference_distance`, `is_native`, `silhouette`, `share_negative`, `mean_of_cluster_means`, `davies_bouldin_euclidean`).

## Troubleshooting

| Message | Cause | What to do |
|---|---|---|
| `...joblib not found (fitted pipelines are not in Git)` | Fresh clone | Run the `--rebuild-artifacts` command |
| `...cannot be loaded with scikit-learn X; it was saved with 1.9.1` | Wrong scikit-learn version | Reinstall with `-c constraints-py312.txt` |
| `...does not match the frozen selection` | The file was changed or comes from another run | Move the Decision Tree files out of `artifacts/task5/`, then rebuild |
| `Rebuilt ... does not reproduce the recorded validation ...` | Different library versions | Use the pinned environment. Nothing was saved. |
| `...the final test was already run` | The development command was run on a clone | Add `--rebuild-artifacts`. Do not delete the ledger. |
| `Kept: ... already exist` | The files are already there | Nothing to do. If only one of the two pipelines is there, move it out of the folder and rebuild. |
| `No module named 'src'` | Wrong folder | Run from the repository root |
| `Missing required columns` or `must be numeric` | Invalid input | Send all 20 keys; use `None` for unknown values, not an empty string |

## Notes for the integrator

- The module has no application dependencies, so it works from a CLI, Streamlit or another front end. Load only joblib files you created yourself.
- PR #5 adds a Task 1-specific `main.py predict` command. Task 5 makes no CLI change, to avoid a conflict.
- The experimental settings are provisional Task 5 decisions: `reports/phase2/task5_experimental_protocol.md`.
