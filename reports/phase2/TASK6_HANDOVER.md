# Task 6: PCA + Application

**Owner: Rodina Mohamed | ID: 23P0191 | GitHub: Rodina761**

### Objective and implementation

Provide two supervised original-versus-PCA comparisons (Logistic Regression and XGBoost cancellation classification), a Logistic Regression original/PCA/LDA comparison, and an end-to-end CLI. src/evaluation/phase2_supervised.py provides the shared experiment framework; src/inference/application.py integrates the team's measured model and clustering results. The Logistic Regression/LDA experiments here are reproducible Task 6 reference experiments for the cross-task comparison; they do not claim that another member completed Task 4.

### PCA/LDA protocol

All representations use the same 20 raw classification inputs, eligible H2 population, 55,254 training rows, 11,841 validation rows, 11,841 test rows and five stratified training folds (seed 42). Country grouping, imputation and one-hot encoding precede StandardScaler and PCA/LDA. Every learned step is inside the pipeline and is refitted in each training CV fold. PCA uses full SVD; training CV chooses a 90% or 95% explained-variance target. The number of components is learned independently within folds and from full training rows on refit. The standardized one-hot representation contains redundant dummy variables, so variance retention is not a guarantee of prediction quality.

Logistic Regression searches C in {0.1, 1, 10} separately for original, PCA and LDA representations, max_iter=3000, with default L2 regularization and no class weighting. PCA searches both variance targets and C (six candidates); original/LDA search three candidates each. Logistic baselines use C=1, with 95% variance for PCA. Binary LDA retains at most classes-1 = one discriminant component and is supervised, so labels supplied to LDA come only from the fitting fold. All choices maximize mean training CV F1.

For XGBoost the original selected hyperparameters from Task 3 are fixed while comparing original features with PCA; the PCA search varies only the two variance targets. This controlled comparison isolates the representation effect and is not a joint retuning of all XGBoost hyperparameters for PCA. The PCA baseline is 95% variance. All classifiers keep their default 0.5 decision threshold.

| Model | Representation | Version | Components | Variance | CV F1 | Validation F1 | Final F1 | ROC-AUC (validation) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic | original | baseline | Original | N/A | 0.7308 | 0.7226 | 0.7326 | 0.8612 |
| logistic | pca | tuned | 41 | 0.9092 | 0.7056 | 0.6988 | 0.7084 | 0.8423 |
| logistic | lda | tuned | 1 | N/A | 0.7176 | 0.7097 | 0.7168 | 0.8565 |
| xgboost | original | tuned | Original | N/A | 0.8123 | 0.8040 | 0.8127 | 0.9266 |
| xgboost | pca | baseline | 45 | 0.9555 | 0.7990 | 0.7970 | 0.8054 | 0.9193 |

PCA reduces the full-training encoded feature count from 61 to 41 components for selected Logistic Regression (90.92% variance), and to 45 for selected XGBoost PCA (95.55%). LDA reduces it to one discriminant dimension. Both PCA models have lower CV F1 than their original-feature counterparts; compression is not beneficial for this particular predictive comparison. Original Logistic Regression also outperforms LDA. XGBoost's axis-aligned trees can lose useful splits when PCA rotates the feature space.

![PCA representation comparison and retained variance](assets/task_6_pca_comparison.png)

Figure T6.1. Same-split training CV and validation F1, and cumulative variance of the fitted PCA transforms. Curves stop at the retained dimensions; final test results did not choose the representation.

### Hyperparameters and timings

| Experiment | Selected parameters | Baseline fit (s) | Tuned refit (s) | Search total (s) |
| --- | --- | ---: | ---: | ---: |
| logistic / original | {"model__C": 1.0} | 0.387 | 0.365 | 7.06 |
| logistic / pca | {"model__C": 1.0, "projection__n_components": 0.9} | 0.446 | 0.479 | 15.74 |
| logistic / lda | {"model__C": 0.1} | 0.604 | 0.428 | 8.86 |
| xgboost / original | {"model__colsample_bytree": 1.0, "model__learning_rate": 0.2, "model__max_depth": 7, "model__min_child_weight": 1, "model__n_estimators": 200, "model__reg_lambda": 5.0, "model__subsample": 0.8} | 0.448 | 0.664 | 29.10 |
| xgboost / pca | {"model__colsample_bytree": 1.0, "model__learning_rate": 0.2, "model__max_depth": 7, "model__min_child_weight": 1, "model__n_estimators": 200, "model__reg_lambda": 5.0, "model__subsample": 0.8, "projection__n_components": 0.95} | 1.847 | 1.824 | 19.23 |

Full baseline and tuned accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion counts, fold scores and final-test rows are saved in outputs/task3_6/. Search time includes folds and refit; fit time includes preprocessing, scaling and the projection. Times are measured on this machine with four compute threads and are not portable speed benchmarks.

### Application workflow

| Capability | Command | Result |
| --- | --- | --- |
| Dataset information and analysis | python main.py analyze | Counts, missing values, types, numeric summaries, targets and limitations |
| Train/tune Tasks 3/6 | python main.py phase2 develop --suite all | Initial baseline and searched experiments; preserves frozen runs |
| Load/rebuild saved pipelines | python main.py phase2 rebuild | Rebuilds recorded parameters on training rows, without search/test scoring |
| Model comparisons/evaluation | python main.py compare | All baseline/tuned CV candidates, frozen selection and final evaluation |
| Hyperparameter results | python main.py tuning | Tasks 1/2/3/5/6 saved supervised and clustering search tables |
| Booking input schema | python main.py schema --example | Complete JSON booking input |
| ADR prediction | python main.py predict --task regression --input examples/phase2_bookings.json | Saved selected regressor estimates ADR |
| Cancellation prediction | python main.py predict --task classification --input examples/phase2_bookings.json | Saved selected classifier gives label/probability |
| Clustering analysis | python main.py cluster-view | K-Means, DBSCAN and Agglomerative comparisons and profiles |
| Live demo | python main.py demo | Both selected pipelines predict three example bookings |

Omit --input on predict to paste booking JSON at the terminal. New bookings use the same required raw schema as Task 3. Missing columns, negative/nonfinite/non-numeric numeric values, Adults <= 0, and Undefined market/channel values are rejected. JSON null is imputed; extra fields are ignored and unseen categories are supported. Regression is an estimate of ADR, not a guaranteed quote. P_canceled is a model probability, not an established calibrated risk estimate.

Historical DBSCAN/Agglomerative cluster profiles are inspectable without retraining. These algorithms do not supply a general unseen-booking predict interface. K-Means can assign a new booking through the existing Task 1 artifact interface. Training Task 1 and clustering components remains accessible through their existing commands; see their handover sections. Prediction never automatically trains or searches when an artifact is missing: it reports the explicit rebuild command instead.

### Deployed model selection

Lowest training 5-fold CV MAE for ADR; highest training stratified 5-fold CV F1 for cancellation; baseline wins exact ties.
Selection covers Linear Regression, scaled/unscaled KNN and XGBoost for ADR, and Decision Tree, XGBoost and Logistic Regression (including the projection variants) for cancellation. The Task 6 application selection uses CV across families; Task 5's own baseline/tuned handover used validation F1, so the rules are recorded separately. Search CV is not nested. All candidate sources are hashed and the deployment manifest is frozen before this final evaluation.

| Task | Selected model | Version | CV selection score | Final test |
| --- | --- | --- | ---: | --- |
| regression | knn_scaled | tuned | 11.4213 | MAE 10.9827; RMSE 21.3546; R2 0.7094 |
| classification | xgboost_classification_original | tuned | 0.8123 | F1 0.8127; ROC-AUC 0.9295 |

The scaled KNN selection reproduces Task 2's scaling/search settings; its selected pipeline is rebuilt on the same training rows without rerunning the search. Its final-test row is the Task 6 application evaluation, distinct from Task 2's earlier unscaled KNN test scores. Final XGBoost Task 3 rows are reused from the existing ledger instead of rescoring them. Repeated final-test commands return saved results.

### Leakage, limitations and checks

All supervised transformations and search steps fit only training folds. Model selection does not use final-test results. Nonetheless, previous team experiments used these holdouts, and exact/related bookings cross the random splits, so the final scores are descriptive rather than newly blind estimates. The raw input feature policy is inherited from booking.py and Task 3. Snapshot-time uncertainty remains for special requests, parking and guest/history attributes. PCA does not remove leakage automatically; LDA must not be fitted using validation/test labels. Clustering comparisons are descriptive: samples, transformations, distance metrics and noise exclusion differ across algorithms and cannot support an unqualified ranking by Silhouette alone.

Automated checks cover holdout isolation during PCA/XGBoost development, frozen artifact integrity, idempotent final evaluation, rebuilding without searches, and saved inference without fitting. The CLI demo uses genuine saved model predictions. Source hash checks accept LF/CRLF line-ending differences, and reject changed values. Training artifacts stay local, excluded from Git.

### Reproduce and integrate

```bash
python -m pip install -r requirements-phase2.txt
python main.py phase2 rebuild
python main.py analyze
python main.py compare
python main.py tuning --name xgboost_regression_original
python main.py cluster-view
python main.py demo
python -m pytest -q
```

For initial experiments before frozen results exist: run python main.py phase2 develop --suite all, then python main.py select-models, python main.py phase2 rebuild, and python main.py phase2 final-test. A fresh clone uses the committed experiment/selection ledgers and rebuilds artifacts; it does not retune against already-scored holdouts. All model parameters, library versions and split hashes are recorded in the frozen metadata. The application can be used through --help without opening a notebook.

Contribution: Rodina implemented and ran the PCA/reference-LDA comparisons, integrated the CLI, froze model selection, added input/provenance checks and tests, and generated the report/figures. The application reuses Menna's Linear Regression/K-Means, Mohamed Tamer's KNN/DBSCAN, the Task 5 Decision Tree/hierarchical handover, and the shared preprocessing policy. Final report assembly and Task 4's owner section remain team work; no final submission archive is created here.
