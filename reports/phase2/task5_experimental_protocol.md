# Task 5 experimental protocol (provisional)

**Owner:** Seifallah Magdy (2301147, `seifallahmagdy`) — Decision Tree classification and Agglomerative clustering.

**Status: provisional Task 5 working protocol. It is not a team-wide approval.** `PHASE_2_README.md` asks the team to agree cleaning rules, features, splits, CV settings and selection metrics in writing. No such record existed in the repository when this protocol was fixed (12 December 2026). These settings reuse the team's committed code wherever possible, so they can be swapped for an agreed protocol later. Every value below lives in `configs/phase2_task5.yaml` or `config.yaml`.

All choices here were fixed **before** any Phase 2 Task 5 experiment was run.

## Shared basis (unchanged team code)

- **Data:** `data/raw/H2.csv` only, loaded through `src/preprocessing/booking.py::load_h2()`.
  - The eligibility rules remove `Undefined` MarketSegment/DistributionChannel rows and Adults ≤ 0, leaving 78,936 of 79,330 rows.
  - Exact duplicate rows are **retained**, as in the team's existing policy.
- **Seed:** `random_seed: 42` (`config.yaml`).
- **Split:** the existing shared classification split from `src/evaluation/xgb_baseline.py`.
  - It is stratified on `IsCanceled` and takes the test split first, giving 70/15/15 = 55,254 / 11,841 / 11,841 rows.
  - The Task 5 code rebuilds it and checks it row by row against the committed `outputs/xgb_classification_splits.csv` before training.

## A. Decision Tree classification

| Item | Task 5 setting |
|---|---|
| Target | `IsCanceled` (positive class 1 = cancelled) |
| Inputs | The shared classification policy, `booking.task_features("classification")`. These are the 20 raw columns used by XGBoost classification. `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `ADR`, `DepositType`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ArrivalDateYear`, `ArrivalDateWeekNumber` and `ArrivalDateDayOfMonth` are excluded by that policy. The policy is not modified here. |
| Preprocessing | The shared `build_preprocessor("classification")`: notebook-derived features, training top-10 Country grouping, median / "Missing" imputation, and one-hot encoding with unseen categories ignored. It is fitted on training rows only, and refitted inside every CV fold. |
| Baseline | The merged Phase 1 pipeline (`src/classification/decision_tree.py::build_pipeline`, scikit-learn defaults, seed 42). Phase 1 output files are not touched. |
| Search | `RandomizedSearchCV`, 50 draws, seed 42, over `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight` and `ccp_alpha`. Values are in `configs/phase2_task5.yaml`. |
| CV | 5-fold `StratifiedKFold` (shuffle, seed 42) on the training split only; the same folds for the baseline and the search |
| Primary metric | F1 of the cancelled class: the search refit metric and the selection rule |
| Secondary metrics | PR-AUC (average precision), ROC-AUC, recall, precision, accuracy, balanced accuracy |
| Threshold | 0.5 (`predict`); not tuned |
| Selection (frozen before the test) | Between the baseline and the tuned model: higher validation F1 (a tie keeps the baseline). The choice, both pipelines' hashes, the data hash and the split hash are written to `task_5_decision_tree_frozen_selection.json`. |
| Final test | Run once, by a separate command, only after the freeze file exists. Both frozen pipelines are scored and the ledger is saved; a repeated command returns the saved ledger. Pipelines are fitted on the **training split**, as in the team runner and Task 1. Nothing is changed after seeing test scores. |

**Sensitivity experiment, separate from the official evaluation.** Many rows share identical model inputs. A group-aware split keeps identical input vectors together:

- Groups are formed by a stable hash of the 20 raw inputs.
- The split covers the official **development rows only** (train + validation), so the official test split stays untouched.
- The frozen hyperparameters are refitted, and nothing is re-tuned.

Results are reported next to the official scores and labelled as sensitivity. They do not replace the team split.

## B. Agglomerative clustering

| Item | Task 5 setting |
|---|---|
| Inputs | `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`. These match the DBSCAN baseline and the Task 1 K-Means proposal. No outcome column and no ADR (the code rejects outcome columns). |
| Population and sample | `load_h2()` eligible rows; a simple random sample of 8,000 rows without replacement, seed 42. This is the same sample as the Phase 1 Agglomerative run. Source row identifiers are saved with every label. |
| Preprocessing | Median imputation → log1p after clipping at 0 (all six inputs are non-negative counts/durations) → `StandardScaler`, fitted on the sample |
| Baseline | Ward, Euclidean, k = 3, on the same sample and preprocessing as the search |
| Search space | k = 2–10; linkage Ward, complete, average, single; metric Euclidean, Manhattan, cosine. Ward is Euclidean only, giving 90 valid configurations. |
| Size constraint | Reject any configuration with a cluster under 2% of the sample. Fixed before the search. |
| Primary metric | Silhouette computed with **the candidate's own distance metric**; higher is better |
| Tie-break | Lower Davies–Bouldin, which is **Euclidean by definition** |
| Stability | 20 seeded resamples (seeds 43–62) of 8,000 eligible rows; the selected configuration is refitted on each. ARI is computed against the reference labels on the shared bookings. Every run plus the mean, median, standard deviation and minimum are reported. Stability is **reported only; it is not a selection filter**, and no exclusion threshold is used. |
| Outcome use | None in fitting or selection. The cancellation rate per cluster is computed afterwards and labelled post-hoc. |

**Not a ranking.** DBSCAN, K-Means and Agglomerative may still differ in populations (full data vs this 8,000-row sample), noise handling and metric sampling. Their scores should not rank the algorithms unless the evaluated observations and feature spaces are comparable.

## Open team decisions that could change comparisons

1. Written approval of the classification protocol: features (the shared policy keeps `Country`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`), split, selection metric, threshold.
2. Retaining exact duplicates, given the cross-split overlap Task 5 measures.
3. Clustering inputs for all three clustering owners, and whether to compare on a common sample.
4. Whether final pipelines should be refitted on train + validation before the final test. Task 5 follows the team runner: training split only.
5. The application input/output format (Task 6).

## Addendum, 13 December 2026 (after the experiments)

Nothing above was changed, and no result was replaced.

- **Prediction point.** An audit of `ReservationStatusDate` showed that 98.3% of cancellations in the development rows were recorded by the day before arrival. On the 6,660 validation bookings still undecided then, the frozen model's precision is 7%. The Decision Tree is therefore described as a retrospective classifier, not as a booking-creation or day-before-arrival forecast (`task_5_prediction_cutoff.json`).
- **Country sensitivity.** An exploratory refit without `Country` was scored on cross-validation and validation only (`task_5_country_sensitivity.csv`). It does not replace the frozen selection. The dataset does not establish `Country` at booking creation, so the frozen model, which depends on it, is not usable for live predictions on new bookings.
- **Reference distances.** Both saved partitions were scored under the same distances (`task_5_agglomerative_reference_distances.csv`). The optimised one is better under cosine only.
- **Dependencies.** `constraints-py312.txt` pins the tested versions.
