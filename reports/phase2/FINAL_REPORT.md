![Faculty of Engineering, Ain Shams University](assets/college_logo.png)

# AIN SHAMS UNIVERSITY

## Faculty of Engineering

### CSE382 - Introduction to Machine Learning

Fall 2026

# Phase 2 Final Project Report

## City Hotel Booking Demand

Regression, Classification, Clustering, and End-to-End Application

**Submission date:** 18 December 2026

### Team members

| Name | Student ID | GitHub username |
| --- | --- | --- |
| Menna Hatem | 23P0022 | mennahatem1306-sys |
| Rodina Mohamed | 23P0191 | Rodina761 |
| Fadi Adel Albert | 23P0198 | fadialbert |
| Mohamed Tamer Mohamed | 22P0243 | MohamedT2004 |
| Seifallah Magdy | 2301147 | seifallahmagdy |
| ______________________________ | __________________ | __________________ |

**Repository URL:** https://github.com/Zareia/MachineLearning_Project_CSE382_Fall26

**Submitted commit SHA:** ________________________

<div style="page-break-after: always; break-after: page;"></div>

<!-- Cover ends here. Keep all team names on the cover above. -->

# Project overview and shared methodology

TODO: Describe the project objective, H2 dataset, EDA, cleaning, prediction points, features, common train/validation/test assignments, CV protocol, and selection metrics. Include relevant figures and dataset counts.

# Task 1: Linear Regression + K-Means

**Owner: Menna Hatem | ID: 23P0022 | GitHub: mennahatem1306-sys**

Package date: 12 December 2026.

### 1. Objective and implementation

This package predicts Average Daily Rate (ADR) with Linear Regression and discovers booking segments with K-Means. ADR is the numerical target, defined in the source as lodging transactions divided by staying nights. It is not automatically the initially quoted room price [1]. The regression model remains scikit-learn LinearRegression throughout; Ridge is not substituted as a tuned version of the same estimator.

The code adopts the reusable team policy in src/preprocessing/booking.py and the test-first split from src/evaluation/xgb_baseline.py. Its saved source-row and CV assignments were verified to match outputs/xgb_regression_splits.csv exactly. This is an executable common-protocol proposal; no later WhatsApp agreement was available to verify. Other owners must check compatibility before the combined ranking.

The initial booking-creation claim is not supported by the available snapshot. The dataset authors generally reconstructed fields relative to the day before arrival [1]. This package is therefore an exploratory pre-arrival estimate of eventual ADR, with remaining per-field availability assumptions. It does not establish leakage-free performance at booking creation. Canceled bookings also require care because a common pre-arrival operational state may not exist for bookings already canceled. No result is presented as a verified live booking-time forecast.

### 2. Shared population, inputs and evaluation

H2 contains 79,330 source rows. The existing team loader trims category whitespace, excludes two Undefined market-segment rows, then two remaining Undefined channel rows, and excludes 390 rows with Adults <= 0. The retained population is 78,936. These eligibility rules restrict coverage; they do not prove the excluded records were errors. ADR zeros and the extreme value 5,400 remain. No target-based clipping or deletion is applied. There are 25,885 exact duplicate rows in the retained population.

Regression reserves 11,841 test rows first, then separates 55,254 training and 11,841 validation rows. Random seed is 42. Five-fold shuffled KFold operates only on training rows. The final holdout is excluded from preprocessing fits, search and selection; both predeclared model versions are scored once after a selection manifest is frozen. Subsequent final-evaluation commands return the recorded ledger instead of rescoring.

Regression uses 20 raw source inputs: LeadTime, ArrivalDateMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal, Country, MarketSegment, DistributionChannel, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType, Agent, Company, CustomerType, RequiredCarParkingSpaces, and TotalOfSpecialRequests. The reusable transformer derives TotalGuests, IsFamily, hasCompany, hasAgent and TotalNights. Raw child/baby, stay-duration and agency/company columns are replaced at the estimator by these derived quantities, matching the reusable team policy.

Country is grouped into the ten most frequent training categories and Other. Numerical inputs use training-median imputation and StandardScaler. Categories use constant Missing imputation and one-hot encoding with unknown-category handling. Agency/company NULL is represented through absence indicators. Country grouping, imputation, encoding and scaling are fitted inside each CV training fold, not on the complete dataset. No PCA is fitted for regression in this package; the PCA owner can reuse the same training splits and model interface.

### 3. Linear Regression: baseline, search and results

The baseline uses fit_intercept=True and no rare-category pooling. GridSearchCV evaluates six pipeline configurations: fit_intercept in [True, False], crossed with OneHotEncoder min_frequency in [None, 0.005, 0.01]. This is 30 training-fold fits plus refitting, selected by minimum mean CV MAE. Pooling changes the representation of rare categories; intercept fitting changes the linear parameterization. Redundant one-hot columns can make some intercept alternatives nearly equivalent. Default fitting alone is not claimed as tuning.

The best parameters are fit_intercept=True and min_frequency=0.005. The tuned model was frozen before the holdout pass. CV MAE is 18.61721314 for the baseline and 18.61721189 for the best search result. This microscopic difference has no practical significance: the search did not materially improve prediction. Further claims of gains are not justified.

| version | evaluation | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| baseline | validation | 18.3595 | 25.4034 | 0.5744 |
| tuned | validation | 18.3595 | 25.4034 | 0.5744 |
| baseline | training_cv_mean | 18.6172 | 31.7631 | 0.4997 |
| tuned | training_cv_mean | 18.6172 | 31.7631 | 0.4997 |
| baseline | final_test | 18.3549 | 25.3561 | 0.5903 |
| tuned | final_test | 18.3549 | 25.3561 | 0.5903 |

Full MSE, fold scores and CV sample standard deviations (ddof=1) are saved in the result CSVs. Recorded baseline fitting took 0.396 seconds, best-model refitting 0.484 seconds, and the full search/refit 12.17 seconds on this machine. CV fits are recorded in the search CSV; timings are not universal performance guarantees.

![Linear Regression validation results](assets/task_1_linear_validation.png)

Figure 1. Baseline and tuned validation predictions over the full ADR range, with error comparison. The isolated high target is retained. The plot is descriptive and was not used to change the frozen configuration. Linear Regression may output negative ADR; outputs are not silently clipped.

### 4. K-Means: baseline, optimization and interpretation

K-Means uses all 78,936 eligible bookings. Inputs are LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Children and Babies: the same six source features as the committed DBSCAN baseline. ADR, cancellation labels, final statuses, status dates and other later outcome fields are excluded from fitting and selection. Median imputation and StandardScaler are fitted on the full clustering population because this is descriptive unsupervised segmentation, not supervised holdout evaluation.

The baseline uses k=3, k-means++ initialization, n_init=10, Lloyd iterations and seed 42. Optimization evaluates k=2 through 8 and initialization in [k-means++, random], with n_init=10 and the same seed: 14 unique configurations. Every candidate fits the full population. Silhouette is calculated on one fixed seeded sample of 2,000 rows, whose source IDs are saved. Davies-Bouldin, inertia and cluster sizes use all fitted rows. No noise points are excluded because K-Means assigns every row.

Selection maximizes sampled silhouette among solutions whose smallest cluster holds at least 1% of the full population. Davies-Bouldin breaks ties. This declared size constraint favors interpretable broad segments and may exclude genuinely small groups; it is not an error-detection rule. No supervised outcome is used to choose parameters. The winner is k=2, init=k-means++, n_init=10.

| version | population | n_clusters | silhouette | davies_bouldin | fit_seconds |
| --- | --- | --- | --- | --- | --- |
| baseline | 78936 | 3 | 0.2816 | 1.3022 | 0.3135 |
| optimized | 78936 | 2 | 0.4261 | 1.0851 | 0.2145 |

The search took 3.30 seconds including metric calculations. Higher silhouette and lower Davies-Bouldin support the selected two-cluster solution under this representation and search. Inertia is also shown as an elbow diagnostic, but it naturally decreases with more clusters and is not the sole selection criterion. All candidates and eligibility decisions are recorded.

| Cluster | Bookings | Fraction | Lead days | Nights | Adults | Children | Babies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 74051 | 0.9381 | 111.4863 | 2.9497 | 1.8533 | 0.0000 | 0.0040 |
| 1 | 4885 | 0.0619 | 85.0045 | 3.3312 | 1.9636 | 1.3910 | 0.0186 |

Profiles use means in original units. Cluster 0 contains 74,051 bookings (93.81%), with no recorded children and about 2.95 nights. Cluster 1 contains 4,885 bookings (6.19%), averaging 1.39 children, 3.37 total guests and 3.33 nights; it is a reasonable family-with-children description. This is descriptive interpretation rather than a verified customer taxonomy. Standardized rare count variables and retained duplicates can strongly influence the separation.

![K-Means search and sizes](assets/task_1_kmeans_search_sizes.png)

Figure 2. Silhouette search, full-population inertia, and optimized cluster sizes. Eligibility is governed by the saved 1% minimum-size rule; a high score alone is insufficient.

![K-Means PCA visualization](assets/task_1_kmeans_pca.png)

Figure 3. Two-dimensional PCA view of a fixed random sample of 8,000 bookings; black crosses indicate projected centroids. K-Means fits the full six-dimensional representation, not the plotted projection. The first two components retain 40.01% of standardized variance, so visual overlap does not fully characterize the original space. Cluster IDs are arbitrary labels. This unsupervised visualization does not satisfy the separate supervised PCA comparison requirement assigned to Task 6.

### 5. Leakage audit, test history and limitations

The target ADR, IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList and DepositType do not enter the regression estimator. DepositType is payment-derived rather than a verified original deposit policy. Calendar fields omitted by the reused transformer are feature-policy decisions, not inherently leakage. Remaining inputs still require availability checks at the intended operating point.

Duplicate records are retained to match the team loader. Exact raw-predictor combinations overlap between training and 4,937 validation rows, and between training and 4,862 reserved-test rows. Random row CV can share related bookings too. Scores may therefore be optimistic and are not a temporal generalization estimate. Older KNN results use different features, population and grouping, so they cannot be ranked directly against these results. Outcome-free grouping and chronological sensitivity experiments would be useful future checks under an agreed protocol.

The final evaluation ledger was written only after current model choices were frozen and artifact/data/split hashes recorded. Legacy repository scripts contain test evaluation code; whether they had previously been run is unknown. Accordingly, the holdout is not claimed to be a freshly blinded team test set. After the current pass, it must not be used to select revised settings. The model remains trained on the training partition; no post-test refit or model change was performed.

### 6. Reproduce and integrate

The published outputs include a final-evaluation ledger, so a new reproduction uses a distinct run directory rather than overwriting that ledger. From the repository root after installing requirements.txt:

```bash
python -m pytest -q
python main.py task1 --run-dir outputs/task1_reproduction
python main.py task1 --component final-test --run-dir outputs/task1_reproduction
python main.py predict --task regression --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
python main.py predict --task clustering --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
```

The final-test command is a final measurement after the declared choices are fixed, not an invitation to retune after inspecting its results. A repeated reproduction is not a new blind evaluation.

Development code: src/regression/linear_phase2.py, src/clustering/kmeans_phase2.py and src/evaluation/task1_protocol.py. Inference: src/inference/task1.py. Settings: configs/phase2_task1.yaml. Results: outputs/task1/tables; figures: outputs/task1/figures and this report's assets. Fitted pipelines are in artifacts/task1 and excluded from Git/submission ZIP; reproduction artifacts use artifacts/task1_reproduction. Saved regression inference takes the raw 20-column schema, including null for unknown values; clustering requires the six numeric inputs. Full schema and integration instructions are in TASK1_HANDOVER.md.

Both pipelines accept a DataFrame/list of booking objects and return ADR predictions or integer cluster labels. Reloaded artifacts reproduced recorded validation predictions and cluster assignments on three examples, without calling fit. ADR outputs are rate units, not total stay prices. Cluster IDs have meaning only with the saved model's profiles.

### 7. Contribution and remaining team work

Menna Hatem's Task 1 package includes the Linear Regression baseline and tuning, full-population K-Means search and profiling, saved-artifact inference, tests, result tables, figures and this report section, developed with AI assistance. It reuses the team's booking preprocessing and existing evaluation protocol; those shared components are not claimed as newly authored Task 1 work. All 34 checks passed in the completed package review, and saved-artifact smoke checks passed. The report must be read and understood by the owner before the individual discussion.

Other owners remain responsible for their model families, supervised PCA/LDA comparisons and the full application. The team still needs to confirm common policies, assemble the combined comparison, choose deployed models, fill other report sections and cover details, and submit the final ZIP. Menna's student ID was supplied by the owner; other members' details remain for the team to complete.

### References

[1] Antonio, N., de Almeida, A., and Nunes, L. Hotel booking demand datasets. Data in Brief, 22 (2019), 41-49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/


# Task 2: KNN Regression + DBSCAN

**Owner:** Mohamed Tamer (22P0243)

### 1. Objective and implementation

KNN Regression estimates the average daily rate (ADR) from booking data under the shared offline evaluation protocol. DBSCAN groups eligible H2 bookings by stay duration, lead time, and guest composition. The Phase 2 implementations are `knn_phase2.py`, `knn_phase2_final_test.py`, and `dbscan_phase2.py`.

### 2. Methods and results

#### KNN Regression

The experiment reused the shared regression input columns and saved row assignments: 55,254 training, 11,841 validation, and 11,841 test bookings. The shared pipeline handles imputation and categorical encoding. Numeric inputs were median-imputed but not scaled in the reported KNN runs. During cross-validation, preprocessing was fitted separately on each fold's training rows.

The baseline used 5 neighbors, uniform weights, and Euclidean distance. The search tested neighbor counts of 5, 15, and 30, uniform and distance weights, and Euclidean and Manhattan distances. All 12 configurations used the same five saved training folds. The lowest mean CV MAE was **12.9575**, achieved with **5 neighbors, distance weights, and Manhattan distance**. These settings were fixed before the Task 2 final test run.

| Version | Evaluation split | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Baseline | Validation | 14.3031 | 24.2210 | 0.6131 |
| Tuned | Validation | 11.9351 | 22.1221 | 0.6773 |
| Baseline | Final test | 14.7282 | 28.0969 | 0.4969 |
| Tuned | Final test | 12.5851 | 26.9209 | 0.5382 |

The search CSV records the scores for all 12 configurations. In a separate run on the 55,254 training bookings, the baseline and tuned pipelines took 0.2260 s and 0.1948 s to fit, respectively. These timings include preprocessing and exclude cross-validation and prediction. The CV console timings include both fitting and scoring. The saved tuned pipeline was reloaded and produced finite ADR estimates for three validation bookings.

Follow-up scaling experiment. StandardScaler was applied to numeric features after median imputation and fitted within each CV training fold. Using the same 12 configurations, five saved folds, and validation split, the scaled baseline achieved validation MAE 12.4904, RMSE 23.5920, and R² 0.6330. The best scaled configuration used 15 neighbors, Manhattan distance, and distance weighting, with mean CV MAE 11.4213 versus 12.9575 for the best unscaled configuration. Its validation MAE was 10.7799, RMSE was 20.2852, and R² was 0.7286. The scaled models were evaluated on CV and validation only. The final-test results above refer to the original unscaled models.

#### DBSCAN

The analysis used 78,936 eligible H2 bookings and six standardized features: lead time, weekend nights, weekday nights, adults, children, and babies. Identical feature vectors were fitted once with their booking counts as sample weights. The grid tested `eps` values of 0.50, 0.75, 1.00, 1.25, and 1.50 and `min_samples` values of 5, 10, and 20. The tuned configuration had the highest sampled Silhouette among the 15 candidates.

| Version | eps | min_samples | Clusters | Noise | Silhouette | Davies–Bouldin | Fit time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.50 | 5 | 186 | 700 (0.89%) | 0.1931 | 1.0458 | 0.4667 |
| Tuned | 1.25 | 20 | 10 | 384 (0.49%) | 0.2960 | 1.0974 | 0.8740 |

Both metrics started from the same random sample of 5,000 bookings (seed 42). Each candidate's noise points were excluded, leaving 4,961 scored bookings for the baseline and 4,979 for the tuned configuration. The evaluated rows can therefore differ by configuration. The script leaves the metrics undefined if fewer than two clusters remain in the sample or every scored booking has a separate label.

### 3. Interpretation and leakage checks

The tuned KNN reduced final-test MAE by 14.6%. Duplicate or similar booking inputs can occur across the shared splits, which may make the reported errors optimistic for unseen booking patterns. The source data also do not establish that every input was available at booking creation. These scores describe offline ADR estimation under the shared protocol. Task 2 used the saved training folds for tuning and scored the final test after fixing the selected settings. Prior use of those same test rows elsewhere in the team was not verified.

DBSCAN used booking features only for fitting and parameter selection. Tuning raised Silhouette and reduced the number of clusters, while Davies–Bouldin increased. The largest cluster contained 53,473 bookings (67.74%), with two adults and a mean lead time of 124.71 days. The second largest contained 15,526 bookings (19.67%), with one adult and a mean lead time of 72.79 days. Noise bookings averaged 10.44 nights, compared with 3.01 nights in the largest cluster. The cluster sizes are uneven, and the results depend on the selected features and scaling.

### Pictures, figures, and attachments

![Tuned DBSCAN clustering shown in a two-component PCA projection](assets/task_2_dbscan_pca.png)

Figure. PCA projection of the tuned DBSCAN labels. The figure shows sampled cluster members and all noise points. Use the table for the full-population noise rate.

### 4. Reproduce and integrate

Run from the repository root with the project environment active:

```bash
python -m src.regression.knn_phase2
python -m src.regression.knn_phase2_final_test
python -m src.clustering.dbscan_phase2
python -m src.regression.knn_phase2_scaled
```

- **KNN:** [Training and search](../../src/regression/knn_phase2.py), [final-test runner](../../src/regression/knn_phase2_final_test.py), [search results](../../outputs/tables/knn_phase2_search.csv), and [final-test results](../../outputs/tables/knn_phase2_final_test.csv).
- **DBSCAN:** [Phase 2 runner](../../src/clustering/dbscan_phase2.py), [parameter search](../../outputs/tables/dbscan_phase2_search.csv), and [tuned cluster profiles](../../outputs/tables/dbscan_phase2_tuned_profiles.csv).
- **KNN scaling experiment:** [Runner](../../src/regression/knn_phase2_scaled.py) and [CV search results](../../outputs/tables/knn_phase2_scaled_search.csv).
- **KNN inference:** The training command regenerates `artifacts/knn_phase2_tuned.joblib`. Load the trusted local artifact with `joblib.load` and call `predict` on a pandas DataFrame containing the raw columns returned by `task_features("regression")` in the shared booking module. The pipeline returns one numeric ADR estimate per input row.
- **DBSCAN integration:** Run the clustering command for batch analysis of H2 bookings. The application can display the generated tables and figure. Label `-1` denotes noise.

### 5. Contribution

Mohamed Tamer adapted the KNN baseline to the shared regression protocol, ran the parameter search and final evaluation, and saved the fitted pipeline. He reproduced the Phase 1 DBSCAN baseline and ran the Phase 2 search, cluster profiling, and PCA visualization. The work builds on Menna Hatem's Phase 1 KNN baseline and the team's shared booking preprocessing and split assignments.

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

# Task 4: Logistic Regression + LDA

**Owner: Fadi Adel Albert | ID: 23P0198 | GitHub: fadialbert**

### 1. Objective and implementation

Task 4 predicts `IsCanceled` with Logistic Regression. It compares a baseline with a tuned model, and three input representations on identical rows and folds: **original features**, **PCA**, and **LDA**. The prediction point is the team's pre-arrival booking snapshot. Inputs are the 20 raw classification columns from `src/preprocessing/booking.py`. The post-booking/outcome fields (ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, DepositType) and ADR are excluded, exactly as for Tasks 3, 5 and 6.

Source files:

- `src/classification/logistic_phase2.py`: experiment, final-test, rebuild and prediction commands.
- `configs/phase2_task4.yaml`: baseline settings and search spaces, fixed before the first run.
- `tests/test_task4.py`: checks pipeline structure, that development never touches test rows, and that the final test is recorded once.

Every learned step is a stage of one scikit-learn `Pipeline`:

| Representation | Pipeline |
| --- | --- |
| Original | booking features → median/constant imputation → one-hot → `StandardScaler` → `LogisticRegression` |
| PCA | … → `StandardScaler` → `PCA` → `LogisticRegression` |
| LDA | … → `StandardScaler` → `LinearDiscriminantAnalysis(n_components=1)` → `LogisticRegression` |

Because the whole chain is one estimator, `cross_validate` and `GridSearchCV` refit imputation, encoding, scaling, PCA/LDA and the classifier on the training part of every fold. LDA is supervised, so it is the step most exposed to leakage. It only ever sees labels of the fold it is fitted on.

The data is the shared protocol from `src/evaluation/phase2_supervised.py`: 78,936 eligible H2 rows, a stratified 70/15/15 split (55,254 / 11,841 / 11,841), five stratified training folds, and seed 42. Before fitting, the split assignment is asserted to be identical to `outputs/xgb_classification_splits.csv`. The baseline original-feature CV F1 (0.7308) reproduces the Task 6 reference value exactly, which confirms that the comparison is like-for-like.

### 2. Methods and results

#### Logistic Regression

Scaling is required: the L1/L2 penalty and PCA both depend on feature scale, so all numeric and one-hot columns are standardised on training rows. Scaling is fitted inside each fold.

- **Baseline:** scikit-learn defaults: `lbfgs`, C = 1, L2 penalty, no class weights, `max_iter=5000`.
- **Search:** exhaustive `GridSearchCV` over 24 candidates on the five training folds. The grid is C ∈ {0.001, 0.01, 0.1, 1, 10, 100} × penalty L2/L1 (`l1_ratio` 0/1) × `class_weight` ∈ {None, balanced}, using the `liblinear` solver. `liblinear` fits both penalties in about 3 s on this data; `saga` needed 45–80 s per fit.
- **Selection:** highest mean training-CV F1 (positive class = canceled); the baseline wins ties. The validation set is diagnostic only. The decision threshold stays at 0.5.
- **Best setting:** C = 0.01, L2, `class_weight="balanced"`.

| Version | Evaluation split / CV | Accuracy | Precision | Recall | F1 | ROC-AUC / PR-AUC | Training time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5-fold CV mean (± F1 std) | 0.7892 | 0.7836 | 0.6846 | 0.7308 ± 0.0021 | 0.8654 / 0.8453 | 0.81 s fit |
| Baseline | Validation | 0.7851 | 0.7846 | 0.6696 | 0.7226 | 0.8612 / 0.8385 | |
| Baseline | Final test | 0.7901 | 0.7836 | 0.6878 | 0.7326 | 0.8659 / 0.8452 | |
| **Tuned** | 5-fold CV mean (± F1 std) | 0.7803 | 0.7281 | 0.7570 | **0.7423 ± 0.0034** | 0.8657 / 0.8432 | 2.20 s refit; 103 s search |
| Tuned | Validation | 0.7822 | 0.7336 | 0.7519 | 0.7426 | 0.8619 / 0.8368 | |
| Tuned | Final test | 0.7825 | 0.7288 | 0.7636 | 0.7458 | 0.8662 / 0.8431 | |

Validation confusion counts (TN / FP / FN / TP): baseline 5,982 / 910 / 1,635 / 3,314; tuned 5,541 / 1,351 / 1,228 / 3,721.

#### Original vs PCA vs LDA

All three representations use the same rows, folds, selection metric and Logistic Regression grid. Only the projection-specific parameters are added:

- **PCA** (full SVD): the retained explained variance is searched over {90%, 95%, 99%}, giving 3 × 24 = 72 candidates. The number of components is learned from the fold's training rows. The baseline uses 95%.
- **LDA:** `svd` solver, or `eigen` with Ledoit–Wolf shrinkage (`shrinkage="auto"`), giving 2 × 24 = 48 candidates. A binary target allows at most classes − 1 = **1** discriminant direction, so `n_components=1` is fixed. The baseline uses `svd`.

The tables below show the selected (tuned) pipeline for each representation, then the untuned baselines.

| Representation | Components / features | Evaluation split / CV | F1 | ROC-AUC / PR-AUC | Training time |
| --- | --- | --- | --- | --- | --- |
| Original | 61 encoded features | CV mean ± std | 0.7423 ± 0.0034 | 0.8657 / 0.8432 | 2.20 s refit; 103 s search |
| | | Validation / Final test | 0.7426 / 0.7458 | 0.8619 / 0.8368 (val) | |
| PCA | 50 components (99.37% variance), 49 non-zero L1 coefficients | CV mean ± std | 0.7428 ± 0.0041 | 0.8655 / 0.8435 | 32.6 s refit; 1,350 s search |
| | | Validation / Final test | 0.7405 / 0.7453 | 0.8610 / 0.8369 (val) | |
| LDA | 1 discriminant (eigen + auto shrinkage) | CV mean ± std | 0.7382 ± 0.0039 | 0.8599 / 0.8362 | 0.71 s refit; 48 s search |
| | | Validation / Final test | 0.7386 / 0.7382 | 0.8563 / 0.8300 (val) | |

| Untuned baseline | Dimensions | CV F1 | Validation F1 | Final-test F1 |
| --- | --- | --- | --- | --- |
| Original | 61 | 0.7308 | 0.7226 | 0.7326 |
| PCA 95% | 45 | 0.7028 | 0.6940 | 0.7037 |
| LDA (svd) | 1 | 0.7176 | 0.7100 | 0.7167 |

Selected parameters:

- Original: `C=0.01`, L2, balanced.
- PCA: `n_components=0.99`, `C=1`, L1, balanced.
- LDA: `solver="eigen"`, `shrinkage="auto"`; then `C=0.001`, L1, balanced.

Accuracy, precision, recall, PR-AUC, confusion counts, per-fold scores and every search candidate are in [`outputs/task4/`](../../outputs/task4/), with the summary in `comparison.csv` and the final results in `final_test_metrics.csv`.

**Choice of PCA dimensionality.** On the 61 scaled training features, 41 components explain 90% of the variance, 45 explain 95% and 50 explain 99%. The curve then flattens to 100% at about 52. The last ~10 directions carry almost no variance because the one-hot dummies of each categorical column sum to 1, which makes them exactly linearly dependent. CV chose 99% (50 components). Cutting deeper, to 41 or 45 components, removed directions that are low-variance but predictive, and F1 fell. The untuned 95% PCA has the worst F1 of all six models.

### 3. Interpretation and leakage checks

**Baseline vs tuned.** Tuning improves CV F1 for every representation: original +0.012, PCA +0.040, LDA +0.021. The main driver is `class_weight="balanced"`, which every winning candidate uses. About 42% of bookings are cancellations, and an unweighted model favours the majority class. Balanced weights raise recall from 0.68 to 0.76 at the cost of precision (0.78 → 0.73), which improves F1. ROC-AUC barely moves (0.8654 → 0.8657). So tuning mainly changed the *operating point* (the trade-off between missed and false cancellations), not how well the model ranks bookings. Strong regularisation (C = 0.01) was preferred for the original features, which suits 61 partly redundant dummy columns. With a single LDA feature, the penalty type and C have almost no effect.

**Did PCA or LDA help?**

- **PCA** did not improve prediction. The tuned PCA model's CV F1 (0.7428) is 0.0005 above the original's, far below one fold standard deviation (≈0.004). Its validation and test F1 are slightly lower. It only matches the original by keeping 99% of the variance, which removes just the redundant one-hot directions. It refits about 15× more slowly (L1 `liblinear` converges slowly on rotated dense components), and its coefficients are no longer interpretable per feature. Under the strict rule PCA has the highest CV mean, but the difference is within noise. **Task 4 therefore recommends the original-feature tuned model** for its simplicity, speed and interpretability.
- **LDA** compresses 61 dimensions to **one** and loses only about 0.004 CV F1 and 0.006 ROC-AUC. Almost all of the linear class separation lies along a single direction. It is slightly worse because LDA assumes Gaussian classes with a shared covariance, which binary dummy columns violate. Shrinkage (`eigen` + `auto`) stabilises that covariance estimate and was selected over `svd`.
- Compared with Task 6's reference run (C only, no class weighting), the wider search raises all three representations by 0.01–0.04 F1. All Logistic Regression variants remain clearly below tuned XGBoost (CV F1 0.8123), because a linear decision boundary cannot represent the interactions the trees capture.

**Leakage and fitting boundaries.**

- **Features:** the input list is the team's leakage-audited classification list. Final reservation status and its date, the assigned room, booking changes, waiting-list days, deposit type and ADR are excluded because they are recorded after booking or derived from the outcome.
- **Fitting:** imputation, encoding, scaling, PCA and LDA are fitted only on training folds inside the pipeline. `tests/test_task4.py` patches `Pipeline.fit`, `predict` and `predict_proba` and asserts that no test row is passed during development. It also asserts that LDA keeps exactly one component.
- **Selection and test:** selection used training CV only. The final test was scored once, after all choices were frozen in `outputs/task4/*_frozen.json`; re-running `final-test` returns the saved ledger.
- **Test history:** Tasks 3, 5 and 6 had already scored this holdout, including Task 6's reference Logistic Regression runs. These numbers are descriptive, not a newly blind estimate.

**Limitations.**

- The team policy retains exact duplicate bookings, so related rows can cross the random splits and make scores optimistic.
- The availability of special requests, parking and guest history at booking time is not verified.
- Probabilities are not calibrated. `class_weight="balanced"` deliberately shifts them upward, so `P_canceled` should be read as a score, not a calibrated risk.
- The 0.5 threshold was not optimised.

### Pictures, figures, and attachments

![Logistic Regression original vs PCA vs LDA, and PCA explained variance](assets/task_4_representation_comparison.png)

Figure T4.1. Left: mean training-CV F1 (bars, ± fold std) and validation F1 (diamonds) for baseline and tuned Logistic Regression on each representation; the dimensions shown are those of the selected model. Right: cumulative explained variance of PCA on the 61 scaled training features, with the 90/95/99% search targets.

![Validation confusion matrices of the selected Task 4 pipelines](assets/task_4_validation_confusion.png)

Figure T4.2. Validation confusion matrices of the selected (tuned) pipelines; positive class = canceled. Balanced weighting trades extra false positives for fewer missed cancellations.

[Full comparison table](../../outputs/task4/comparison.csv) · [Final test metrics](../../outputs/task4/final_test_metrics.csv)

### 4. Reproduce and integrate

```bash
# From the repository root, in the Python 3.12 environment (requirements.txt + constraints-py312.txt)
python -m src.classification.logistic_phase2 develop      # baselines + grid searches (~25 min, mostly PCA); preserves frozen runs
python -m src.classification.logistic_phase2 rebuild      # fresh clone: refit saved pipelines from frozen params, no search/test
python -m src.classification.logistic_phase2 final-test   # already recorded: prints the saved results
python -m src.classification.logistic_phase2 predict --input examples/phase2_bookings.json
python -m src.classification.logistic_phase2 predict --representation lda --input examples/phase2_bookings.json
python -m pytest -q tests/test_task4.py
```

- **Code files:** `src/classification/logistic_phase2.py`, `configs/phase2_task4.yaml`, `tests/test_task4.py`.
- **Result tables and figures:** `outputs/task4/`, which contains, per representation, `logistic_*_metrics.csv`, `_search.csv`, `_cv_folds.csv`, `_frozen.json` and `_confusion.png`, plus `comparison.csv`, `comparison.png`, `final_test_metrics.csv`, `final_test.json` and `classification_splits.csv`. The figures are copied to `reports/phase2/assets/task_4_*.png`.
- **Saved artifacts:** six fitted pipelines (baseline and tuned × original/PCA/LDA) in `artifacts/task4/*.joblib`. They are git-ignored; regenerate them with `rebuild`, which checks that validation F1 matches the recorded value.
- **Application interface:** input is the same 20-column booking JSON as Task 3/6 (`examples/phase2_bookings.json`), validated by `src.inference.task5.validate_bookings`. Output per booking is `{"IsCanceled": 0/1, "P_canceled": float}`. Prediction only loads saved pipelines and never fits.

### 5. Contribution

Fadi Adel Albert implemented the Task 4 experiment module, its configuration and tests. He ran the baseline and tuned searches for the original, PCA and LDA representations on the shared splits, recorded the single final-test evaluation, and wrote this section. The work reuses the team's shared preprocessing, split protocol and evaluation helpers (`booking.py`, `phase2_supervised.py`). Task 6 (Rodina Mohamed) owns the cross-model PCA comparison and the application.


# Task 5: Decision Tree Classification + Hierarchical Clustering

**Owner: Seifallah Magdy | ID: 2301147 | GitHub: seifallahmagdy**

Results generated on 12 December 2026. Every number below comes from the files in `outputs/task5/tables/`, produced by the commands in section 4. The experimental settings are a **provisional Task 5 protocol** ([task5_experimental_protocol.md](task5_experimental_protocol.md)). The team's written Phase 2 agreement was not available, so they are not presented as team-wide decisions.

### 1. Objective and implementation

- **Decision Tree:** predict whether a booking is eventually cancelled (`IsCanceled`, positive class 1). This is a **retrospective classification experiment** on completed records, not a reliable predictor of future cancellations; section 3 gives the evidence.
- **Agglomerative clustering:** describe booking segments from booking attributes only, with no outcome used for fitting or selection.

Source files:

- `src/classification/decision_tree_phase2.py`: baseline vs tuned, freeze, one-time final test, duplicate audit, group-aware sensitivity. The baseline pipeline is the merged Phase 1 `decision_tree.build_pipeline()`.
- `src/clustering/agglomerative_phase2.py`: Phase 2 baseline, search and stability. It reuses the helpers in `src/clustering/agglomerative.py` and the metrics in `src/evaluation/clustering.py`.
- `src/inference/task5.py`: application interfaces.
- `configs/phase2_task5.yaml`: all Task 5 settings. Seed, split and CV folds come from `config.yaml`.
- `src/evaluation/task5_qc.py`, `src/evaluation/task5_timing.py`: checks added after the experiments (reference distances, unknown inputs, prediction cutoff, Country sensitivity).
- `tests/test_task5_*.py`.

Phase 1 outputs (`outputs/decision_tree_classification_*`, `outputs/tables/agglomerative_*`) are unchanged.

### 2. Methods and results

#### Decision Tree Classification

**Features and preprocessing.** The tree uses the team's shared classification policy (`booking.task_features("classification")`), the same 20 raw inputs as XGBoost.

- **Excluded:** `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `ADR`, `DepositType`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, and the arrival year, week and day.
- **Preprocessing:** the shared `build_preprocessor("classification")`. It adds TotalGuests, IsFamily, hasCompany, hasAgent and TotalNights; groups Country into the training top 10 plus "Other"; fills missing values with the median or "Missing"; and one-hot encodes categories, ignoring unseen ones. This gives 61 encoded columns.
- **Fitting boundary:** everything is fitted on training rows, and refitted inside every CV fold.

**Data, split and CV.**

- **Rows:** `load_h2()` keeps 78,936 of 79,330 rows; exact duplicates are retained.
- **Split:** the shared stratified, test-first split (seed 42): 55,254 train / 11,841 validation / 11,841 test. It was rebuilt and checked row by row against `outputs/xgb_classification_splits.csv` (match: true).
- **CV:** 5-fold `StratifiedKFold` on the training split only.

**Baseline and search.**

- **Baseline:** scikit-learn defaults with seed 42 (gini, unlimited depth). The search used the same folds.
- **Search:** `RandomizedSearchCV`, 50 draws, seed 42, refit on F1, over:
  - `criterion` {gini, entropy}
  - `max_depth` {4, 6, 8, 10, 12, 15, 20, 25, None}
  - `min_samples_split` {2, 10, 20, 50, 100}
  - `min_samples_leaf` {1, 5, 10, 20, 50, 100}
  - `max_features` {None, sqrt, 0.5}
  - `class_weight` {None, balanced}
  - `ccp_alpha` {0, 1e-5, 1e-4, 1e-3}
- **Best configuration:** gini, `max_depth=15`, `min_samples_split=10`, `min_samples_leaf=1`, `max_features=None`, `class_weight=balanced`, `ccp_alpha=1e-5`. The tree has depth 15 and 1,202 leaves, versus depth 50 and 9,153 leaves for the baseline.

**Selection metric and threshold.** F1 of the cancelled class, at threshold 0.5.

**Selection rule, fixed before running:** higher validation F1, with a tie keeping the baseline. The choice was frozen on 12 Dec 2026 at 09:13:30 UTC, with pipeline, data and split hashes, in `task_5_decision_tree_frozen_selection.json`.

| Version | Evaluation | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | PR-AUC | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5-fold CV (mean ± std) | 0.822 ± 0.003 | 0.817 ± 0.003 | 0.785 ± 0.005 | 0.791 ± 0.005 | 0.788 ± 0.004 | 0.821 ± 0.003 | 0.714 ± 0.003 | CV 6.1 s |
| Baseline | Validation | 0.825 | 0.819 | 0.792 | 0.786 | **0.789** | 0.823 | 0.720 | fit 0.87 s |
| Tuned | 5-fold CV (mean ± std) | 0.825 ± 0.004 | 0.823 ± 0.005 | 0.779 ± 0.004 | 0.811 ± 0.007 | **0.795 ± 0.005** | 0.900 ± 0.003 | 0.866 ± 0.005 | search 32.0 s (250 fits) |
| Tuned | Validation | 0.819 | 0.816 | 0.777 | 0.796 | 0.787 | **0.900** | **0.869** | refit 0.73 s |

Validation confusion matrices `[[TN, FP], [FN, TP]]`: baseline `[[5873, 1019], [1058, 3891]]`; tuned `[[5762, 1130], [1009, 3940]]`.

**Frozen selection: baseline.** Its validation F1 (0.7893) is above the tuned model's (0.7865), so the rule kept the baseline. The selection was not changed after seeing these numbers. The tuned tree had the higher CV F1, and the validation gap (0.003) is smaller than one CV standard deviation, so on F1 the two are effectively tied.

**Final test (run once, after the freeze, at 09:21:10 UTC; 11,841 rows):**

| Version | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (frozen selection) | 0.826 | 0.822 | 0.792 | 0.793 | 0.792 | 0.826 | 0.721 |
| Tuned (reference) | 0.821 | 0.818 | 0.776 | 0.803 | 0.789 | 0.900 | 0.868 |

Test confusion matrices: baseline `[[5861, 1031], [1025, 3924]]`; tuned `[[5744, 1148], [975, 3974]]`. The test results agree with validation: nearly equal F1 (0.792 vs 0.789), and much better ranking for the tuned tree. They measure how well completed records are classified, not how well future cancellations are predicted.

**Feature importance (tuned tree; association, not causation).** Impurity importance summed back to input columns:

- Country 0.254, mostly `Country_PRT` at 0.232
- LeadTime 0.237
- MarketSegment 0.131
- TotalOfSpecialRequests 0.119
- ArrivalDateMonth 0.056
- CustomerType 0.055
- PreviousCancellations 0.040

#### Agglomerative Clustering

**Features, sample and preprocessing.**

- **Inputs:** LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies. These are the same six inputs as DBSCAN and the Task 1 K-Means proposal. Outcome columns are rejected by the code, and ADR is not used.
- **Sample:** a seeded simple random sample (seed 42) of 8,000 of the 78,936 `load_h2` rows, the same sample as Phase 1 (fingerprint `93aedda6576ba581`). Full hierarchical clustering needs O(n²) memory: about 256 MB here versus about 25 GB for all rows.
- **Row IDs:** every label is saved with its `source_row`.
- **Preprocessing:** median imputation → log1p (inputs clipped at 0) → `StandardScaler`, fitted on the sample.

**Search, fixed before running.**

- **Space:** k = 2–10; linkage Ward, complete, average, single; metric Euclidean, Manhattan, cosine. Ward is Euclidean only, giving 90 configurations.
- **Size floor:** reject any configuration with a cluster under 2% of the sample.
- **Score:** silhouette computed with each candidate's own distance metric.
- **Tie-break:** Davies–Bouldin, which is Euclidean by definition.
- **Stability:** 20 seeded resamples, reported but not used to select.
- **Outcome:** `IsCanceled` is used only as a post-hoc profile column.

**Search outcome:** 90 configurations in 493 s; 78 were rejected by the size floor, 12 qualified, and no metric was undefined.

| Version | Population / sample | Configuration | Clusters (sizes) | Silhouette (own metric) | Silhouette (Euclidean) | Davies–Bouldin (Euclidean) | Fit time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 78,936 / 8,000 | Ward, Euclidean, k=3 | 7,419 / 45 / 536 (smallest 0.56%) | 0.447 | 0.447 | 0.766 | 3.85 s |
| Optimized | same sample and preprocessing | average, cosine, k=4 | 581 / 2,666 / 1,544 / 3,209 (smallest 7.3%) | 0.517 | 0.300 | 1.252 | 3.84 s |

**Common reference distances.** The native silhouettes (0.447 and 0.517) use different distances, so they cannot be compared with each other. The table scores both saved partitions under the same distances, on the same 8,000 rows and the same scaled inputs. No clustering was refitted.

| Silhouette under | Baseline | Optimized | Better |
| --- | --- | --- | --- |
| Euclidean (baseline's native metric) | 0.447 | 0.300 | Baseline |
| Manhattan (native to neither) | 0.474 | 0.360 | Baseline |
| Cosine (optimized model's native metric) | 0.132 | 0.517 | Optimized |

**Reading the comparison.** Neither partition is better under every distance. The optimized one wins under cosine only; the baseline wins under Euclidean and Manhattan, and on Davies–Bouldin. The native increase from 0.447 to 0.517 is therefore **not** an improvement on a common scale. What the optimized configuration adds is the 2% size floor, which the baseline breaks, and much better stability. The baseline's higher Euclidean and Manhattan scores go with a 92.7% cluster plus two small groups that lie far from it.

**Stability (ARI against refits on 20 seeded resamples, seeds 43–62; 753–872 shared bookings per run):**

| Version | Mean | Median | Std | Min | Max |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.197 | −0.002 | 0.321 | −0.046 | 1.000 |
| Optimized | 0.968 | 1.000 | 0.067 | 0.782 | 1.000 |

The baseline reproduces its partition in only 2 of 20 resamples (ARI 1.0); 10 runs are at or below zero. The optimised configuration reproduces almost perfectly. Its weakest runs are 0.782, 0.804 and 0.876, and every run is listed in `task_5_agglomerative_stability.json`.

**Cluster profiles** (original values; the cancellation rate is computed afterwards and played no role in fitting):

| Version | Cluster | Share | What distinguishes it | Post-hoc cancel rate |
| --- | --- | --- | --- | --- |
| Baseline | 0 | 92.7% | No babies; one booking of 7,419 has children | 42.4% |
| Baseline | 1 | 0.6% (45) | Every booking with babies | 28.9% |
| Baseline | 2 | 6.7% (536) | Bookings with children and no babies (536 of the 537 in the sample); ADR mean 164 | 36.2% |
| Optimized | 0 | 7.3% | Bookings with a child or baby (all but one in the sample); ADR mean 160 | 35.6% |
| Optimized | 1 | 33.3% | Weekday-only stays (0 weekend nights), 2+ adults, median lead time 84.5 days | 47.3% |
| Optimized | 2 | 19.3% | Single-adult bookings, median lead time 35 days, 8.4% repeat guests | 36.3% |
| Optimized | 3 | 40.1% | Stays that include a weekend, 2+ adults, median lead time 84 days | 41.3% |

**Why the baseline looks like this.** Children and babies are rare non-zero counts (babies in under 1% of bookings). After scaling, those few points sit far from everything else, so Euclidean Ward separates them first. Cosine distance on the standardised features compares the *pattern* of a booking (which inputs are above or below average) rather than its magnitude. The result is four composition segments: families, weekday-only stays, solo travellers and weekend stays. A higher silhouette does not prove these are commercially useful segments; they are descriptive groupings of this sample.

### 3. Interpretation and leakage checks

**Duplicates and generalisation (`task_5_duplicate_audit.json`).**

- **Exact duplicate source rows:** 25,885 rows repeat another row on all 31 columns.
- **Shared inputs:** only 50,340 distinct 20-feature input vectors exist among 78,936 rows; 44.5% of rows share their inputs with another row. 1,993 input groups are different records that happen to have identical inputs.
- **Cross-split overlap:**
  - 4,785 validation rows (40.4%) have an identical input vector in training; 4,315 of them are exact copies of a training record.
  - For 96.6% of these matches, the validation label equals the training majority label for those inputs.
  - Matched validation rows cancel at 58.9%, versus 30.2% for unmatched rows.
  - 4,833 test rows (40.8%) also match inputs in training (counted without reading test labels before the final test).
- **Conflicting labels:** only 232 of 36,697 distinct training input vectors carry both outcomes.

This is **not evidence of target leakage**: the inputs exclude outcome fields. It does make random-split scores optimistic for models that memorise.

**Group-aware sensitivity experiment, separate from the official evaluation.**

- **How:** the official development rows (train + validation, test untouched) were re-split so that identical input vectors never appear on both sides (`GroupShuffleSplit` on a stable hash of the 20 inputs).
- **What was refitted:** both frozen configurations, with no re-tuning.
- **Validation F1:** baseline 0.789 → **0.732**; tuned 0.787 → **0.772**.
- **ROC-AUC:** baseline 0.823 → 0.775; tuned 0.900 → 0.879.

The unpruned baseline gains the most from repeated inputs; the regularised tree generalises better to unseen input combinations. These are sensitivity results, not replacements for the team split.

**Prediction point: the data does not support a real-time forecast, at booking creation or one day before arrival.** The model is a **retrospective classifier of completed booking records**. The reasons are in the dataset paper ([António et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)) and in the recorded dates.

- **What the paper documents:** input values refer to the day before arrival. They come from the bookings table, replaced by the change log's value where it had changed. `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` come from the bookings table only. The paper names no intended prediction point, and it does not say which values a booking cancelled before that day receives.
- **Booking creation:** not supported, because no value is documented as of creation.
- **One day before arrival:** not supported either, because by then almost every cancellation had already happened.

| Development rows (train + validation) | Count |
| --- | --- |
| Cancellations | 27,271 |
| Recorded before the cutoff (arrival date minus one day) | 26,431 |
| Recorded on the cutoff day | 383 |
| Recorded on the arrival day, after the cutoff | 457 |
| **Share already recorded by the cutoff** | **98.3%** (median 58 days before arrival) |
| Bookings already made and still undecided at the cutoff | 37,735, of which 2.7% later cancelled or did not show up |

On the 6,660 validation bookings that were still undecided at the cutoff, the frozen baseline reaches F1 0.118, precision 0.069 and ROC-AUC 0.631 (tuned: 0.115, 0.066 and 0.703). The headline scores therefore do not describe day-before performance. Dates have day precision only, so the order of events within the cutoff day is unknown.

**Which inputs the snapshot supports:**

| Inputs | Documented source | Assessment |
| --- | --- | --- |
| LeadTime, ArrivalDateMonth, weekend and week nights, Adults, Children, Babies, Meal, MarketSegment, DistributionChannel, ReservedRoomType, Agent, Company, CustomerType | Bookings table and change log (plus lookup tables for Meal, MarketSegment and DistributionChannel) | Documented as of the day before arrival. For bookings cancelled earlier, the paper does not say which values apply. |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Bookings table, change log and customer profile notes; defined relative to the creation of the current booking | Documented, with the clearest timing |
| `Country` | Bookings table, change log and nationality table | **Uncertain.** The paper warns that hotels commonly do not know the correct nationality until check-in. It does not say whether this field was corrected then. PRT is recorded for 23.3% of check-outs, but 60.7% of cancellations and 57.2% of no-shows. |
| `TotalOfSpecialRequests` | Bookings table and change log; sum of all requests | **Uncertain.** The snapshot is documented, but not when each request was made. 53.2% of check-outs have one, against 19.9% of cancellations. |
| `RequiredCarParkingSpaces` | Bookings table and change log | **Uncertain.** All 1,640 development bookings with a space checked out; none was cancelled or a no-show. This suggests recording at or near arrival, which is an inference the paper does not state. |

**Country sensitivity (validation; training and validation rows only).** Model A is the frozen pipeline with `Country` set to unknown. Model B is an **exploratory** refit of the same configuration on the same training split without `Country`. It was not searched, not saved and not scored on the test split, and it does not replace the frozen model.

| Configuration | Case | F1 | Recall | ROC-AUC | PR-AUC | 5-fold CV F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | Frozen, as recorded | 0.789 | 0.786 | 0.823 | 0.720 | 0.788 ± 0.004 |
| Baseline | A: frozen, Country unknown | 0.485 | 0.389 | 0.618 | 0.507 | not applicable |
| Baseline | B: trained without Country | 0.761 | 0.755 | 0.806 | 0.701 | 0.765 ± 0.004 |
| Tuned | Frozen, as recorded | 0.787 | 0.796 | 0.900 | 0.869 | 0.795 ± 0.005 |
| Tuned | A: frozen, Country unknown | 0.521 | 0.415 | 0.617 | 0.626 | not applicable |
| Tuned | B: trained without Country | 0.764 | 0.772 | 0.875 | 0.846 | 0.768 ± 0.006 |

**A model that depends on `Country` is not usable for live booking-creation predictions.** The dataset does not establish the value of `Country` at booking creation, and filling it in does not solve the prediction-point problem above. Training with `Country` adds 0.02 to 0.03 F1. The much larger loss in A comes from using a tree that was built around `Country` without giving it one. For the application, this means the frozen model should not be used when `Country` is unknown. If the team cannot rely on that field, a model trained without it is the safer option, but that would be a new model needing its own selection and evaluation. With special requests unknown, the frozen baseline's F1 is 0.745; with parking unknown, 0.785; with all three unknown, 0.484.

**Test-set history.**

- **Phase 1:** the Decision Tree test split was never scored.
- **Phase 2:** it was scored exactly once, after the freeze, through the hash-checked ledger. A repeated command returns the saved ledger.
- **Before the team pipeline:** an earlier standalone experiment by the same author scored its own test split, on a de-duplicated population with a different split and features. It informed no Phase 2 choice, and none of its numbers are used here.

**Fitting boundaries.**

- **Decision Tree:** every learned step sits inside the scikit-learn pipeline, which is refitted per fold.
- **Clustering:** preprocessing is fitted on the sample, which is a descriptive, transductive analysis. The configuration was selected without any label.

**Limitations.**

- **Not a future-cancellation predictor:** 98.3% of cancellations were already recorded by the day before arrival, and precision on the bookings still undecided then is 7%.
- **Depends on `Country`:** validation F1 falls from 0.789 to 0.485 when it is unknown, and its availability at booking creation is not established.
- **Selected model:** the frozen baseline outputs near-binary probabilities (an unpruned tree), so its PR-AUC and ROC-AUC are low. The tuned pipeline is saved and available for ranking-based uses.
- **Threshold:** not tuned (0.5).
- **Earlier exploration:** a Phase 1 trial search (5 November) had already been run on the same 8,000 rows with five inputs including ADR. The Phase 2 rules were fixed before the Phase 2 runs, but not without knowledge of that trial.
- **Clustering sample:** results describe 8,000 sampled bookings (10%).
- **Not a ranking:** DBSCAN and K-Means use the same inputs but the full population, other preprocessing and their own metric sampling, so their scores should not rank the algorithms.
- **No unseen-booking prediction:** `AgglomerativeClustering` cannot assign new bookings.

### Pictures, figures, and attachments

![Decision Tree baseline vs tuned on validation](assets/task_5_decision_tree_comparison.png)

Figure 5.1. Validation metrics for the baseline and tuned Decision Tree. F1 is effectively tied; the tuned tree ranks bookings much better (ROC-AUC, PR-AUC).

![Decision Tree ROC and precision-recall curves](assets/task_5_decision_tree_roc_pr.png)

Figure 5.2. Validation ROC and precision-recall curves. The baseline's near-binary probabilities give a two-segment curve; the tuned tree produces graded scores.

![Decision Tree validation confusion matrices](assets/task_5_decision_tree_confusion_matrices.png)

Figure 5.3. Validation confusion matrices at threshold 0.5.

![Decision Tree final test confusion matrices](assets/task_5_decision_tree_test_confusion_matrices.png)

Figure 5.4. Final test confusion matrices, computed once after the selection was frozen.

![Decision Tree randomized search](assets/task_5_decision_tree_search.png)

Figure 5.5. Mean 5-fold CV F1 of each of the 50 sampled configurations by max_depth and class weight. Shallow trees underfit; the best scores sit at depth 12–15 or unlimited.

![Decision Tree feature importance](assets/task_5_decision_tree_feature_importance.png)

Figure 5.6. Tuned-tree impurity importance summed over one-hot columns. It shows association with the model's splits, not causation.

![Agglomerative baseline vs optimized metrics](assets/task_5_agglomerative_metrics_comparison.png)

Figure 5.7. Silhouette under each model's own metric, and Euclidean Davies–Bouldin. The two silhouette bars use different distances and must not be compared with each other; see the common reference-distance table.

![Agglomerative silhouette search](assets/task_5_agglomerative_search_silhouette.png)

Figure 5.8. Silhouette (own metric) across the 90 configurations. The high k=2 scores belong to splits that isolate tiny groups and were rejected by the 2% size floor.

![Agglomerative cluster sizes](assets/task_5_agglomerative_cluster_sizes.png)

Figure 5.9. Cluster sizes: the baseline's 45- and 536-booking groups versus four optimised segments of 581 to 3,209 bookings.

![Agglomerative PCA view](assets/task_5_agglomerative_pca_2d.png)

Figure 5.10. The sample projected on two principal components (41% of the variance), for visualisation only. Clustering used all six scaled inputs.

![Agglomerative dendrogram](assets/task_5_agglomerative_dendrogram.png)

Figure 5.11. Dendrogram of the optimised configuration (last 30 merges), with the cut that gives four clusters.

Supporting result files:

- [Decision Tree metadata](../../outputs/task5/tables/task_5_decision_tree_metadata.json)
- [Search results](../../outputs/task5/tables/task_5_decision_tree_search.csv)
- [Final-test ledger](../../outputs/task5/tables/task_5_decision_tree_final_test.json)
- [Group sensitivity](../../outputs/task5/tables/task_5_decision_tree_group_sensitivity.csv)
- [Prediction cutoff audit](../../outputs/task5/tables/task_5_prediction_cutoff.json)
- [Country sensitivity](../../outputs/task5/tables/task_5_country_sensitivity.csv)
- [Agglomerative reference distances](../../outputs/task5/tables/task_5_agglomerative_reference_distances.csv)
- [Agglomerative cluster labels](../../outputs/task5/tables/task_5_agglomerative_cluster_labels.csv)
- [Agglomerative profiles](../../outputs/task5/tables/task_5_agglomerative_cluster_profiles.csv)
- [Agglomerative stability](../../outputs/task5/tables/task_5_agglomerative_stability.json)

### 4. Reproduce and integrate

```bash
# Python 3.12: install the tested versions
python -m pip install -r requirements.txt -c constraints-py312.txt
# Fresh clone: restore the fitted files from the frozen settings, then check
python -m src.classification.decision_tree_phase2 --rebuild-artifacts
python -m pytest -q
```

How the saved results were produced. Every command except the Agglomerative one refuses to overwrite them:

```bash
python -m src.classification.decision_tree_phase2               # baseline, CV, search, validation, freeze
python -m src.classification.decision_tree_phase2 --final-test  # once, after the freeze (repeat = saved ledger)
python -m src.clustering.agglomerative_phase2                   # 90 configurations, 20-run stability (rewrites its files)
python -m src.evaluation.task5_qc                               # reference distances, unknown inputs (no fitting)
python -m src.evaluation.task5_timing                           # prediction cutoff, Country sensitivity
```

- **Code:** `src/classification/decision_tree_phase2.py`, `src/clustering/agglomerative_phase2.py`, `src/inference/task5.py`, `src/utils/task5.py`, `configs/phase2_task5.yaml`.
- **Results:** `outputs/task5/tables/` (metrics, CV folds, search, feature importance, freeze and final-test ledger, duplicate audit, sensitivity, clustering results, labels, profiles, stability) and `outputs/task5/figures/`.
- **Saved artifacts:** `artifacts/task5/task_5_decision_tree_{baseline,tuned}.joblib` and `task_5_agglomerative_preprocessor.joblib`. They are not in Git. On a fresh clone, `--rebuild-artifacts` restores all three. It refits the frozen configurations and saves them only if the recorded validation metrics, the sampled rows and the cluster labels are reproduced. It never searches, selects, scores the test split or writes a result table. On a fresh clone with the pinned Python 3.12 environment, the rebuilt trees, their predictions on all 11,841 validation rows and all 8,000 cluster labels were identical to the originals.
- **Dependencies:** the results were produced on Python 3.14.0 with scikit-learn 1.9.1, and reproduced on Python 3.12.15 with the same library versions. `requirements.txt` alone can install a newer release, and pipelines saved with 1.9.1 do not load in 1.10.0. `constraints-py312.txt` pins every tested version.
- **Application interfaces** ([TASK5_HANDOVER.md](TASK5_HANDOVER.md)):
  - `predict_cancellation(records, variant=None)` returns `IsCanceled_pred` and `P_canceled` from the frozen pipeline, as a retrospective classification of the given record. It validates the 20 raw inputs, imputes missing values and accepts unseen categories, and raises a clear error if an artifact is missing.
  - `load_agglomerative_results()` returns the saved labels with `source_row`, profiles, metrics, stability and figure paths, with `predict_supported: false`. There is no predict for unseen bookings.

### 5. Contribution

- **Seifallah Magdy:** the Task 5 protocol, the Decision Tree tuning, freeze and final test, the duplicate audit and group-aware sensitivity experiment, the Agglomerative Phase 2 search and stability analysis, the application interfaces, the tests and this section.
- **Built on:** the merged Phase 1 Task 5 work (PR #4), the team's shared loading and preprocessing (`booking.py`), and the evaluation split from the XGBoost runner (Rodina). The clustering inputs follow the DBSCAN baseline (Mohamed Tamer) and the Task 1 K-Means proposal (Menna Hatem).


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

# Combined comparison and final model selection

TODO: Combine all baseline/tuned results under the shared protocol. Justify the deployed regression and classification models using validation/CV evidence. Report final test results separately. Summarize clustering comparisons and any population differences.

# Leakage audit

TODO: Cover feature availability, direct/indirect leakage, preprocessing and dimensionality-reduction fitting, CV/tuning boundaries, clustering outcome exclusion, and final test history across all tasks.

# Conclusions and limitations

TODO: Summarize findings, limitations, and useful next steps supported by the experiments.

# Setup and reproduction

TODO: Provide the environment/dependencies, exact training/evaluation commands, artifact regeneration commands, and application startup/demo steps.

# References

TODO: Cite the dataset publication and sources actually used.
