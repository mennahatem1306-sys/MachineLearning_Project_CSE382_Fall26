"""Task 5 Phase 2: Agglomerative baseline vs optimised on the six shared clustering inputs.

    python -m src.clustering.agglomerative_phase2

Provisional Task 5 protocol (not a team approval): reports/phase2/task5_experimental_protocol.md.
Writes outputs/task5/ only; the Phase 1 outputs/tables/agglomerative_* files are not touched.
AgglomerativeClustering cannot assign unseen bookings: src/inference/task5.py loads the saved results instead.
"""

import json
from time import perf_counter

import joblib
import pandas as pd

from src.clustering import agglomerative as agg
from src.preprocessing.booking import load_h2
from src.utils.config import PROJECT_ROOT, load_config, set_seed
from src.utils.task5 import ArtifactsExist, output_dirs, task5_config, write_json

PREFIX = "task_5_agglomerative"
SCORE = "silhouette_fit_metric"  # silhouette under the candidate's own distance metric


def run(df=None, root=None, t5=None):
    config, t5 = load_config(), t5 or task5_config()
    s, seed = t5["agglomerative"], config["random_seed"]
    features, floor = list(s["features"]), s["search"]["min_cluster_fraction"]
    agg.check_features(features)
    set_seed(seed)
    dirs = output_dirs(root)
    df, audit = load_h2(PROJECT_ROOT / config["paths"]["raw_data"]) if df is None else (df, {"retained_rows": len(df)})
    sample = agg.draw_sample(df, s["sample_size"], seed)
    preprocessor = agg.build_preprocessor(log1p=s["log1p"]).fit(sample[features])
    X = preprocessor.transform(sample[features])
    print(f"Task 5 Agglomerative: {len(sample):,} of {len(df):,} eligible bookings (seed {seed}); {features}", flush=True)

    labels, results = {}, {}
    baseline = dict(s["baseline"])
    started = perf_counter()
    labels["baseline"] = agg.fit_labels(X, **baseline)
    results["baseline"] = {**agg.evaluate(X, labels["baseline"], baseline), "fit_seconds": perf_counter() - started}

    started = perf_counter()
    grid = agg.search(X, s["search"])
    search_seconds = perf_counter() - started
    best = agg.select_best(grid, floor, score=SCORE)
    started = perf_counter()
    labels["optimized"] = agg.fit_labels(X, **best)
    eligible = grid[grid["min_cluster_fraction"] >= floor].dropna(subset=[SCORE])
    results["optimized"] = {**agg.evaluate(X, labels["optimized"], best), "fit_seconds": perf_counter() - started,
                            "search_seconds": search_seconds, "configs_evaluated": len(grid),
                            "configs_meeting_size_floor": len(eligible),
                            "selection": f"max silhouette under the candidate's own metric; Davies-Bouldin "
                                         f"(Euclidean) tie-break; every cluster >= {floor:.0%} of the sample"}
    for r in results.values():
        r["fractions"] = {k: v / len(sample) for k, v in r["sizes"].items()}
    stability = {name: agg.stability(df, sample, labels[name], preprocessor, features, results[name]["params"],
                                     s["stability_runs"], s["sample_size"], seed) for name in results}

    metadata = {
        "protocol": "Provisional Task 5 protocol (reports/phase2/task5_experimental_protocol.md); not a team approval",
        "algorithm": "AgglomerativeClustering", "features": features,
        "preprocessing": ("median impute -> log1p(clip at 0) -> " if s["log1p"] else "median impute -> ")
                         + "StandardScaler, fitted on the sample",
        "population": {"source": "src.preprocessing.booking.load_h2 (team eligibility; duplicates retained)",
                       "eligible_rows": len(df), "data_audit": audit},
        "sample": {"size": len(sample), "seed": seed, "method": "simple random, no replacement",
                   "fingerprint": agg.fingerprint(sample.index), "row_id": "source_row (load_h2 / H2.csv row index)"},
        "configurations": {name: r["params"] for name, r in results.items()},
        "metric_notes": {"silhouette_fit_metric": "selection score; uses the candidate's own distance metric",
                         "silhouette_euclidean": "reported for comparability",
                         "davies_bouldin": "Euclidean by definition; tie-break only"},
        "stability": f"{s['stability_runs']} resamples (seeds {seed + 1}-{seed + s['stability_runs']}); reported only, "
                     "not a selection filter",
        "outcome_use": "IsCanceled appears only as a post-hoc profile column, after fitting and selection",
        "predict_supported": False,
        "predict_note": "AgglomerativeClustering cannot assign unseen bookings; the saved labels are historical "
                        "assignments of this sample.",
        "test_split_used": False,
    }

    t = dirs["tables"]
    joblib.dump(preprocessor, dirs["artifacts"] / f"{PREFIX}_preprocessor.joblib")
    sample[features].assign(**{f"{n}_cluster": l for n, l in labels.items()}).to_csv(
        t / f"{PREFIX}_cluster_labels.csv", index_label="source_row")
    for name, r in results.items():
        write_json({**r, "stability_summary": stability[name]["summary"]}, t / f"{PREFIX}_{name}_results.json")
    write_json(stability, t / f"{PREFIX}_stability.json")
    write_json(metadata, t / f"{PREFIX}_metadata.json")
    grid.to_csv(t / f"{PREFIX}_search.csv", index=False)
    pd.concat([agg.profile(sample, l, features, s["profile_columns"]).assign(configuration=n)
               for n, l in labels.items()]).to_csv(t / f"{PREFIX}_cluster_profiles.csv")
    rows = pd.DataFrame([{"configuration": n, **r["params"], "silhouette_fit_metric": r[f"silhouette_{r['params']['metric']}"],
                          "silhouette_euclidean": r["silhouette"], "davies_bouldin": r["davies_bouldin"],
                          "min_cluster_fraction": r["min_cluster_fraction"], "sizes": str(r["sizes"]),
                          "fit_seconds": r["fit_seconds"], "stability_ari_mean": stability[n]["summary"]["mean"],
                          "stability_ari_median": stability[n]["summary"]["median"],
                          "stability_ari_min": stability[n]["summary"]["min"]} for n, r in results.items()])
    rows.to_csv(t / f"{PREFIX}_comparison.csv", index=False)

    f = dirs["figures"]
    agg._plot_sizes(labels, f / f"{PREFIX}_cluster_sizes.png")
    agg._plot_dendrogram(X, best, s["dendrogram_leaves"], f / f"{PREFIX}_dendrogram.png")
    agg._plot_pca(X, labels, results, seed, f / f"{PREFIX}_pca_2d.png")
    agg._plot_search(grid, f / f"{PREFIX}_search_silhouette.png", column=SCORE,
                     label="silhouette (candidate's own metric)")
    agg._plot_comparison(rows, f / f"{PREFIX}_metrics_comparison.png",
                         columns=((SCORE, "own metric, higher is better"),
                                  ("davies_bouldin", "Euclidean, lower is better")))
    for name, r in results.items():
        metric = r["params"]["metric"]
        print(f"{name}: {r['params']} silhouette({metric})={r['silhouette_' + metric]:.4f} "
              f"DB={r['davies_bouldin']:.4f} sizes={r['sizes']} stability median ARI="
              f"{stability[name]['summary']['median']:.3f}", flush=True)
    return results, stability


def rebuild_artifacts(df=None, root=None):
    """Fresh clone only: restore the fitted preprocessor. The sample is redrawn and both saved configurations are
    refitted; nothing is saved unless every committed row identifier, input and cluster label is reproduced.
    No search, and no result table is written."""
    dirs = output_dirs(root)
    path = dirs["artifacts"] / f"{PREFIX}_preprocessor.joblib"
    if path.exists():
        raise ArtifactsExist(f"{path} already exists; nothing was rebuilt. Move it elsewhere first to rebuild it.")
    metadata = json.loads((dirs["tables"] / f"{PREFIX}_metadata.json").read_text(encoding="utf-8"))
    saved = pd.read_csv(dirs["tables"] / f"{PREFIX}_cluster_labels.csv", index_col="source_row")
    if df is None:
        df, _ = load_h2(PROJECT_ROOT / load_config()["paths"]["raw_data"])
    features = metadata["features"]
    sample = agg.draw_sample(df, metadata["sample"]["size"], metadata["sample"]["seed"])
    preprocessor = agg.build_preprocessor(log1p="log1p" in metadata["preprocessing"]).fit(sample[features])
    X = preprocessor.transform(sample[features])
    rebuilt = sample[features].assign(**{f"{name}_cluster": agg.fit_labels(X, **params)
                                         for name, params in metadata["configurations"].items()})
    if list(rebuilt.index) != list(saved.index) or not (rebuilt[saved.columns].to_numpy() == saved.to_numpy()).all():
        raise RuntimeError("The committed sample rows or cluster labels are not reproduced; nothing saved.")
    joblib.dump(preprocessor, path)
    return {"preprocessor": path}


if __name__ == "__main__":
    run()
