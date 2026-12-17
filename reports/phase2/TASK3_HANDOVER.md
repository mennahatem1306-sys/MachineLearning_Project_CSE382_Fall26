# Task 3: XGBoost Regression + Classification

**Owner: Rodina Mohamed | ID: 23P0191 | GitHub: Rodina761**

### Objective and protocol

Implement baseline and tuned XGBoost for ADR and IsCanceled using H2 only. The reusable experiment runner is src/evaluation/phase2_supervised.py; standalone saved-model inference is src/inference/xgboost_phase2.py. The common booking policy retains 78,936 of 79,330 source rows: Undefined market/channel rows and Adults <= 0 are excluded. It retains 25,885 exact duplicate rows; exclusion rules restrict the supported population.

The exact existing source-row assignments and training CV folds are checked before fitting. Both tasks use 55,254 training, 11,841 validation and 11,841 final-test rows, seed 42 and test-first 70/15/15 splits. Classification is stratified; regression uses shuffled KFold and classification StratifiedKFold (five folds). Country grouping, median/constant imputation and one-hot encoding are fitted inside each training fold. The tree models use dense one-hot features without scaling. Artifacts remain fitted on training rows only.

### Hyperparameter optimization

The baseline uses XGBoost defaults except seed 42 and a four-thread resource limit. Each task evaluates eight RandomizedSearchCV candidates on the same five training folds. Search space: 100/200/300 trees, depth 3/5/7, learning rate 0.03/0.1/0.2, min_child_weight 1/5, subsample 0.8/1.0, colsample_bytree 0.8/1.0 and reg_lambda 1/5. Search random_state=42. Selection minimizes mean CV MAE for regression and maximizes mean CV F1 for classification; baseline wins exact ties. Validation results are diagnostic. Selection CV is not nested and can be optimistic. There is no early stopping, target clipping, class weighting or threshold search. Classification uses predict() at the default 0.5 threshold.

### Regression results

| Version / evaluation | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| baseline / CV mean | 12.8341 | 30.7629 | 0.4906 |
| baseline / CV std | 0.2352 | 15.6390 | 0.3598 |
| baseline / Validation | 12.3594 | 18.8405 | 0.7659 |
| baseline / Final test | 12.3673 | 19.5238 | 0.7571 |
| tuned / CV mean | 11.8560 | 28.4618 | 0.5751 |
| tuned / CV std | 0.3150 | 15.7557 | 0.2891 |
| tuned / Validation | 11.5029 | 17.9879 | 0.7866 |
| tuned / Final test | 11.4793 | 18.1001 | 0.7912 |

Selected version: **tuned**. Best searched parameters: `{"model__colsample_bytree": 1.0, "model__learning_rate": 0.2, "model__max_depth": 7, "model__min_child_weight": 1, "model__n_estimators": 200, "model__reg_lambda": 5.0, "model__subsample": 0.8}`.

Baseline fit: 0.497 s; tuned refit: 0.758 s; baseline CV: 2.29 s; complete search including refit: 27.53 s. Fit time includes preprocessing; elapsed times depend on machine load.

### Classification results

| Version / evaluation | accuracy | precision | recall | F1 | ROC_AUC | PR_AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline / CV mean | 0.8431 | 0.8410 | 0.7702 | 0.8040 | 0.9256 | 0.9129 |
| baseline / CV std | 0.0054 | 0.0067 | 0.0094 | 0.0071 | 0.0034 | 0.0038 |
| baseline / Validation | 0.8426 | 0.8453 | 0.7630 | 0.8020 | 0.9228 | 0.9098 |
| baseline / Final test | 0.8466 | 0.8460 | 0.7739 | 0.8084 | 0.9256 | 0.9133 |
| tuned / CV mean | 0.8487 | 0.8437 | 0.7831 | 0.8123 | 0.9285 | 0.9167 |
| tuned / CV std | 0.0052 | 0.0055 | 0.0096 | 0.0070 | 0.0033 | 0.0036 |
| tuned / Validation | 0.8432 | 0.8416 | 0.7697 | 0.8040 | 0.9266 | 0.9141 |
| tuned / Final test | 0.8498 | 0.8488 | 0.7796 | 0.8127 | 0.9295 | 0.9181 |

Selected version: **tuned**. Best searched parameters: `{"model__colsample_bytree": 1.0, "model__learning_rate": 0.2, "model__max_depth": 7, "model__min_child_weight": 1, "model__n_estimators": 200, "model__reg_lambda": 5.0, "model__subsample": 0.8}`.

Baseline fit: 0.448 s; tuned refit: 0.664 s; baseline CV: 2.65 s; complete search including refit: 29.10 s. Fit time includes preprocessing; elapsed times depend on machine load.

### Interpretation and leakage audit

Tuning lowers regression CV MAE and improves classification CV F1. RMSE exceeds MAE because larger errors have greater influence. A useful cancellation ranking does not establish calibrated probabilities or a business-optimal threshold. The final test is evaluated after the configuration is frozen; repeated commands return the saved ledger. Existing team scripts already used these holdouts, so these are descriptive final scores and not a newly blind team test.

The prediction point is an exploratory pre-arrival snapshot. Final reservation status/date, assigned room, booking changes, waiting-list duration and deposit type are excluded; IsCanceled is excluded from ADR inputs, and ADR from cancellation inputs. Source-history variables, country, special requests and parking still require booking-time availability verification. Remaining fields are not certified as available at booking creation. Duplicate/related bookings can cross random splits; a future temporal/group split could produce lower scores. Task 3 raw predictor overlap with training: regression validation 4,937 rows; classification validation 4,785 rows.

![Regression validation predictions](assets/task_3_regression_validation.png)

Figure T3.1. Full-range held-out validation predictions; no errors or targets are clipped.

![Cancellation validation confusion matrices](assets/task_3_classification_confusion.png)

Figure T3.2. Baseline and tuned validation confusion matrices, positive class = canceled.

### Reproduction and application handover

```bash
python -m pip install -r requirements-phase2.txt
python -m src.evaluation.phase2_supervised develop --suite task3
python -m src.evaluation.phase2_supervised rebuild
python -m src.evaluation.phase2_supervised final-test --suite task3
python -m src.inference.xgboost_phase2 --task regression --input examples/task1_bookings.json
python -m src.inference.xgboost_phase2 --task classification --input examples/task1_bookings.json
```

A fresh clone already contains frozen results: develop preserves those results, while rebuild regenerates missing fitted pipelines from the recorded parameters and checks validation metrics before saving. It performs no search or test scoring. Models are loaded with integrity checks, and inference never fits. The required 20 raw columns and their types are recorded in each frozen JSON; use the complete booking example and JSON null for unknown values. Extra fields are ignored, unseen categories are encoded safely, and invalid numeric inputs are rejected. Output is ADR or IsCanceled plus P_canceled in input order.

Results, per-fold values, all search candidates, split assignments, dataset hashes, library versions, best settings and timing are under outputs/task3_6/. Git excludes artifacts/task3_6/*.joblib; these remain available locally for the discussion. Text-file checks recognize LF/CRLF line-ending differences without accepting changed values. Source datasets are not rewritten.

Contribution: Rodina implemented the search/freeze/rebuild workflow, ran both experiments, added inference and protocol tests, and generated this report from measured outputs. This builds on the team's shared booking preprocessing and split policy. Task 6 separately compares model families for deployment.
