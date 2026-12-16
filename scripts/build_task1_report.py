"""Assemble Task 1's report from recorded results; leave other owners' sections alone."""

from pathlib import Path
import shutil

import pandas as pd

from src.evaluation.task1_protocol import directories, read_json
from src.utils.config import PROJECT_ROOT


def markdown_table(frame):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "/")
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def main():
    p = directories()
    linear = read_json(p["tables"] / "linear_frozen_selection.json")
    km = read_json(p["tables"] / "kmeans_metadata.json")
    final = read_json(p["tables"] / "linear_final_test.json")
    metrics = pd.read_csv(p["tables"] / "linear_metrics.csv")
    metrics = pd.concat([metrics, pd.DataFrame(final["results"])], ignore_index=True)
    show = metrics.loc[metrics.evaluation.ne("training_cv_std"), ["version", "evaluation", "MAE", "RMSE", "R2"]]
    clusters = pd.read_csv(p["tables"] / "kmeans_metrics.csv")
    profiles = pd.read_csv(p["tables"] / "kmeans_optimized_profiles.csv")
    cluster_show = clusters[["version", "population", "n_clusters", "silhouette", "davies_bouldin", "fit_seconds"]]
    profile_show = profiles[["cluster", "bookings", "fraction", "LeadTime", "TotalNights", "Adults", "Children", "Babies"]].copy()
    profile_show.columns = ["Cluster", "Bookings", "Fraction", "Lead days", "Nights", "Adults", "Children", "Babies"]
    best = linear["best_parameters"]
    assets = PROJECT_ROOT / "reports/phase2/assets"
    for name in ["linear_validation.png", "kmeans_pca.png", "kmeans_search_sizes.png"]:
        shutil.copy2(p["figures"] / name, assets / f"task_1_{name}")

    section = f'''# Task 1: Linear Regression + K-Means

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

The best parameters are fit_intercept={best['model__fit_intercept']} and min_frequency={best['preprocessing__columns__categorical__encode__min_frequency']}. The tuned model was frozen before the holdout pass. CV MAE is {linear['baseline_cv_MAE']:.8f} for the baseline and {linear['best_cv_MAE']:.8f} for the best search result. This microscopic difference has no practical significance: the search did not materially improve prediction. Further claims of gains are not justified.

{markdown_table(show)}

Full MSE, fold scores and CV sample standard deviations (ddof=1) are saved in the result CSVs. Recorded baseline fitting took {metrics.loc[metrics.version.eq('baseline') & metrics.evaluation.eq('validation'),'fit_seconds'].iloc[0]:.3f} seconds, best-model refitting {metrics.loc[metrics.version.eq('tuned') & metrics.evaluation.eq('validation'),'fit_seconds'].iloc[0]:.3f} seconds, and the full search/refit {linear['search_seconds']:.2f} seconds on this machine. CV fits are recorded in the search CSV; timings are not universal performance guarantees.

![Linear Regression validation results](assets/task_1_linear_validation.png)

Figure 1. Baseline and tuned validation predictions over the full ADR range, with error comparison. The isolated high target is retained. The plot is descriptive and was not used to change the frozen configuration. Linear Regression may output negative ADR; outputs are not silently clipped.

### 4. K-Means: baseline, optimization and interpretation

K-Means uses all 78,936 eligible bookings. Inputs are LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Children and Babies: the same six source features as the committed DBSCAN baseline. ADR, cancellation labels, final statuses, status dates and other later outcome fields are excluded from fitting and selection. Median imputation and StandardScaler are fitted on the full clustering population because this is descriptive unsupervised segmentation, not supervised holdout evaluation.

The baseline uses k=3, k-means++ initialization, n_init=10, Lloyd iterations and seed 42. Optimization evaluates k=2 through 8 and initialization in [k-means++, random], with n_init=10 and the same seed: 14 unique configurations. Every candidate fits the full population. Silhouette is calculated on one fixed seeded sample of 2,000 rows, whose source IDs are saved. Davies-Bouldin, inertia and cluster sizes use all fitted rows. No noise points are excluded because K-Means assigns every row.

Selection maximizes sampled silhouette among solutions whose smallest cluster holds at least 1% of the full population. Davies-Bouldin breaks ties. This declared size constraint favors interpretable broad segments and may exclude genuinely small groups; it is not an error-detection rule. No supervised outcome is used to choose parameters. The winner is k={km['best_parameters']['n_clusters']}, init={km['best_parameters']['init']}, n_init={km['best_parameters']['n_init']}.

{markdown_table(cluster_show)}

The search took {km['search_total_seconds']:.2f} seconds including metric calculations. Higher silhouette and lower Davies-Bouldin support the selected two-cluster solution under this representation and search. Inertia is also shown as an elbow diagnostic, but it naturally decreases with more clusters and is not the sole selection criterion. All candidates and eligibility decisions are recorded.

{markdown_table(profile_show)}

Profiles use means in original units. Cluster 0 contains 74,051 bookings (93.81%), with no recorded children and about 2.95 nights. Cluster 1 contains 4,885 bookings (6.19%), averaging 1.39 children, 3.37 total guests and 3.33 nights; it is a reasonable family-with-children description. This is descriptive interpretation rather than a verified customer taxonomy. Standardized rare count variables and retained duplicates can strongly influence the separation.

![K-Means search and sizes](assets/task_1_kmeans_search_sizes.png)

Figure 2. Silhouette search, full-population inertia, and optimized cluster sizes. Eligibility is governed by the saved 1% minimum-size rule; a high score alone is insufficient.

![K-Means PCA visualization](assets/task_1_kmeans_pca.png)

Figure 3. Two-dimensional PCA view of a fixed random sample of 8,000 bookings; black crosses indicate projected centroids. K-Means fits the full six-dimensional representation, not the plotted projection. The first two components retain {sum(km['pca_explained_variance_ratio']):.2%} of standardized variance, so visual overlap does not fully characterize the original space. Cluster IDs are arbitrary labels. This unsupervised visualization does not satisfy the separate supervised PCA comparison requirement assigned to Task 6.

### 5. Leakage audit, test history and limitations

The target ADR, IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList and DepositType do not enter the regression estimator. DepositType is payment-derived rather than a verified original deposit policy. Calendar fields omitted by the reused transformer are feature-policy decisions, not inherently leakage. Remaining inputs still require availability checks at the intended operating point.

Duplicate records are retained to match the team loader. Exact raw-predictor combinations overlap between training and {linear['raw_predictor_overlap']['validation_rows_with_exact_raw_predictors_in_train']:,} validation rows, and between training and {linear['raw_predictor_overlap']['test_rows_with_exact_raw_predictors_in_train']:,} reserved-test rows. Random row CV can share related bookings too. Scores may therefore be optimistic and are not a temporal generalization estimate. Older KNN results use different features, population and grouping, so they cannot be ranked directly against these results. Outcome-free grouping and chronological sensitivity experiments would be useful future checks under an agreed protocol.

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
'''
    report_dir = PROJECT_ROOT / "reports/phase2"
    (report_dir / "TASK1_SECTION.md").write_text(section, encoding="utf-8")
    cover = '''![Faculty of Engineering](assets/college_logo.png)

# CSE382 - Phase 2

## Linear Regression + K-Means

Menna Hatem | mennahatem1306-sys

Student ID: 23P0022

Task 1 report and application handover

12 December 2026

Package for team review and integration

<div style="page-break-after: always; break-after: page;"></div>

'''
    (report_dir / "TASK1_REPORT.md").write_text(cover + section, encoding="utf-8")
    combined = report_dir / "FINAL_REPORT.md"
    text = combined.read_text(encoding="utf-8")
    start = text.index("# Task 1: Linear Regression + K-Means")
    end = text.index("# Task 2: KNN Regression + DBSCAN", start)
    text = text[:start] + section + "\n\n" + text[end:]
    blank = "| ______________________________ | __________________ | __________________ |"
    if "| Menna Hatem |" not in text:
        text = text.replace(blank, "| Menna Hatem | 23P0022 | mennahatem1306-sys |", 1)
    text = text.replace("| Menna Hatem | Not provided | mennahatem1306-sys |", "| Menna Hatem | 23P0022 | mennahatem1306-sys |")
    text = text.replace("**Repository URL:** ______________________________", "**Repository URL:** https://github.com/Zareia/MachineLearning_Project_CSE382_Fall26")
    combined.write_text(text, encoding="utf-8")
    print("Updated Task 1 only in combined report and wrote standalone report.")


if __name__ == "__main__":
    main()
