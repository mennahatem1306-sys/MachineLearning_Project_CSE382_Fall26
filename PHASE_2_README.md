# Phase 2: tasks and handover guide

Read your task below before choosing in the WhatsApp poll. Choose up to two preferences; each person will take one task. Owners are confirmed in WhatsApp, and everyone chooses their own branch name.

**Official submission: 18 December 2026, following the updated team announcement.** Internal deadlines below are proposed for the team. All times are Cairo time.

## What I need from every task owner

1. **Working code:** pushed from your own GitHub account, with your branch/PR link and the exact command to run it.
2. **Results:** baseline versus tuned/optimized results, search settings, best parameters, relevant tables/figures, and training time.
3. **Application handover:** input columns/types, output format, and how to load/run your component. Provide saved pipelines for selected prediction models, including fitted preprocessing and transformations.
4. **Your report section:** fill in your task's section in the [combined report](reports/phase2/FINAL_REPORT.md); add your name on its cover page. Explain what you did, why, results, leakage risks, and limitations. Include your reproduction command.
5. **A short explanation:** enough for the rest of the team to understand your work for the discussion. Tell us early if you are blocked.

## Task 1: Linear Regression + K-Means

**Do:**
- Run baseline and tuned Linear Regression. Document the estimator/pipeline settings searched; fitting defaults alone is not tuning.
- Run baseline and optimized K-Means. Investigate the number of clusters; use the full dataset where practical.

**Hand over:** regression results, K-Means metrics, cluster sizes/profiles, a 2D cluster plot, runnable code, and your report section.

## Task 2: KNN Regression + DBSCAN

**Do:**
- Run baseline and tuned KNN with appropriate scaling. Search relevant settings such as neighbors, weights, and distance.
- Run baseline and optimized DBSCAN, investigating `eps` and `min_samples`.

**Hand over:** regression results, DBSCAN metrics, cluster count, noise percentage, cluster/noise interpretation, a 2D plot, code, and your report section. Explain noise exclusion and any metric sampling.

## Task 3: XGBoost Regression + Classification

**Do:**
- Run baseline and tuned XGBoost for both ADR prediction and cancellation prediction.
- Use the shared evaluation setup and review existing Phase 1 feature/filtering choices before reusing old results.

**Hand over:** both models' results, search settings/best parameters, reusable prediction pipelines, code, and your report section. The deployed models will be chosen from the full comparison, not assumed in advance.

## Task 4: Logistic Regression + LDA

**Do:**
- Run baseline and tuned Logistic Regression with appropriate preprocessing/scaling.
- Apply LDA inside the training pipeline.
- With Task 6, compare Logistic Regression using **original features versus PCA versus LDA**, on the same splits.

**Hand over:** classification results, the three-way comparison, fitted transformations/pipeline, code, and your report section. Explain the dimensionality and performance changes.

## Task 5: Decision Tree Classification + Hierarchical Clustering

**Do:**
- Run baseline and tuned Decision Tree classification.
- Run baseline and optimized Agglomerative Clustering; investigate cluster count and linkage/distance choices.
- Use a documented reproducible sample if full-data hierarchical clustering is too expensive.

**Hand over:** classification results, clustering metrics, cluster profiles, a 2D plot, a dendrogram where practical, code, and your report section. State sample differences clearly when comparing algorithms.

## Task 6: PCA + application

**Do:**
- Compare at least **two supervised models with and without PCA**, including Logistic Regression with Task 4. Choose the second model with its owner early.
- Report explained variance and justify the number of retained components.
- Build the CLI or GUI and connect everyone's components. Each model owner helps integrate and fix their own code.

**Hand over:** PCA comparisons, code, your report section, and a working application that lets us:
- View dataset information, analysis, model comparisons, and tuning results.
- Train models or load saved artifacts.
- Enter booking information and obtain ADR and cancellation predictions.
- Run or view clustering analysis and see the selected models' evaluation information.

Inference must load saved pipelines without retraining at startup. Share required input/output formats early so other owners can prepare their handovers.

## Shared rules: read before running experiments

- Use **H2.csv only**. Keep comparable row populations and fixed splits within each supervised task.
- Agree on cleaning rules, task-specific input features, split assignments, CV settings, and selection metrics in WhatsApp by **10 Dec, 9 PM**. Task 1 posts the regression proposal, Task 4 the classification proposal, and the three clustering owners agree on clustering inputs. Task 6 posts the application input/output format. Record the decisions in shared code/configuration or a short linked note.
- Existing Phase 1 scores use different setups; do not rank models from those scores without rerunning them under the common protocol.
- Model-specific transformations are allowed. Fit supervised imputation, encoding, scaling, PCA/LDA, and feature selection on training data only, including inside CV folds.
- Use validation/CV for tuning. Freeze choices before final test evaluation; document any previous test-set use honestly. Never use outcome labels to optimize clustering.
- **Regression results:** MAE, MSE and/or RMSE, R2, validation/CV, and final test results.
- **Classification results:** accuracy, precision, recall, F1, confusion matrix, ROC-AUC and/or PR-AUC where appropriate, CV, and final test results.
- **Clustering results:** Silhouette, Davies-Bouldin, cluster sizes/profiles, and parameter justification. Explain undefined metric cases, noise handling, and sampling.

## Deadlines

| When | What is needed |
| --- | --- |
| 9 Dec, 9 PM | Choose preferences; confirm owners in WhatsApp. |
| 10 Dec, 9 PM | Shared experiment rules, chosen PCA models, and application input/output format agreed in writing. |
| 12 Dec, 9 PM | Runnable baseline code and application skeleton. |
| 14 Dec, 9 PM | Tuning, PCA/LDA, and validation/CV comparisons finished; model choices frozen. |
| 15 Dec, 9 PM | Final test results, saved prediction pipelines, and individual report sections handed over. |
| 16 Dec, 9 PM | Complete application and assembled report ready. |
| 17 Dec, 9 PM | Reproduction check on another member's machine, demo rehearsal, and ZIP ready. |
| 18 Dec | Official submission by the course's announced cutoff. |

Work in parallel after agreeing on the shared setup. PCA/LDA owners need the selected model interfaces early; the application owner needs everyone's inputs/outputs early. Neither should wait for all tuning to finish. Report blockers in WhatsApp with what you need and from whom.

## Final team check

Everyone supplies their own report section. Choose who assembles the report and submits the ZIP in WhatsApp; these are additional coordination duties, not separate technical tasks.

Include source, configuration, dependencies, report, results, exact run commands, GitHub URL, and submitted commit SHA. Exclude trained/fitted model files, environments, and caches from the ZIP; keep working saved artifacts locally for the discussion. Include a dedicated leakage audit and justified final model selection in the combined report.

Everyone must understand the complete workflow, since discussion questions may cover any task. Grading: **40% discussion, 40% technical, 20% report**. No per-person model quota is specified.

Source: [project specification](CSE382_Project_Description_Milestones.pdf). The task division and internal deadlines above are team planning choices.

## Report editing and PDF export

Everyone edits their own section in [FINAL_REPORT.md](reports/phase2/FINAL_REPORT.md). Add all six names on the cover page. Put pictures in `reports/phase2/assets/` and insert their Markdown image links outside code blocks so they appear in the PDF.

In the Python 3.12 environment from the [main README](README.md#setup), install the three optional export packages once from the repository root:

```bash
python -m pip install -r requirements-report.txt -c constraints-py312.txt
```

Generate or refresh the PDF after editing:

```bash
python scripts/export_phase2_report.py
```

Open `output/pdf/Phase_2_Report.pdf`. The exporter includes the college logo, cover, tables, images, and page numbers. The editable Markdown, logo, and export script belong in Git; the generated demo PDF is ignored. Supporting file links do not embed attachments into the PDF. See the [report instructions](reports/phase2/README.md) for details.
