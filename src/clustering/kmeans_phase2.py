"""Compare baseline and optimized K-Means using booking features only."""

from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.evaluation.task1_protocol import context, directories, task1_config, provenance, save_json

FORBIDDEN = {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType", "BookingChanges"}


def validate_inputs(features):
    if not features or FORBIDDEN.intersection(features):
        raise ValueError("K-Means inputs must exclude targets, outcomes, and post-booking fields.")


def select_best(table, min_fraction):
    valid = table.loc[table.silhouette.notna() & table.davies_bouldin.notna()]
    eligible = valid.loc[valid.min_cluster_fraction.ge(min_fraction)]
    if eligible.empty:
        raise ValueError("No candidate satisfies the declared minimum cluster fraction; review the representation explicitly.")
    return eligible.sort_values(["silhouette", "davies_bouldin", "n_clusters", "init"],
                                ascending=[False, True, True, True]).iloc[0]


def measure(Z, labels, sample):
    _, counts = np.unique(labels, return_counts=True)
    sampled = labels[sample]
    defined = 2 <= len(np.unique(sampled)) < len(sampled)
    return {"silhouette": float(silhouette_score(Z[sample], sampled)) if defined else None,
            "davies_bouldin": float(davies_bouldin_score(Z, labels)) if 1 < len(counts) < len(Z) else None,
            "min_cluster_fraction": float(counts.min() / len(Z)),
            "clusters_represented_in_metric_sample": int(len(np.unique(sampled)))}


def profiles(df, features, labels):
    values = df[features].copy()
    values["TotalNights"] = df.StaysInWeekendNights + df.StaysInWeekNights
    values["TotalGuests"] = df[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    values["cluster"] = labels
    counts = values.groupby("cluster").size().rename("bookings")
    result = values.groupby("cluster").mean().join(counts)
    result["fraction"] = result.bookings / len(df)
    for name in ["MarketSegment", "CustomerType", "Meal"]:
        grouped = pd.DataFrame({"cluster": labels, name: df[name].to_numpy()}).groupby("cluster")[name]
        result[f"modal_{name}"] = grouped.agg(lambda s: s.value_counts().index[0] if s.notna().any() else "Missing")
        result[f"modal_{name}_share"] = grouped.agg(lambda s: s.value_counts(normalize=True).iloc[0] if s.notna().any() else 0)
    return result


def run():
    """Fit baseline and candidate clusters, then save the selected solution."""
    paths = directories()
    config, df, audit, data_path = context()
    settings = task1_config()["clustering"]
    features, seed = settings["features"], config["random_seed"]
    validate_inputs(features)
    X = df[features]
    if np.isinf(X.to_numpy(dtype=float)).any() or (X < 0).any().any():
        raise ValueError("Negative/infinite clustering values require review.")
    preprocessing = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    Z = preprocessing.fit_transform(X)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(df), size=min(settings["metric_sample_size"], len(df)), replace=False))
    pd.Series(df.index[sample], name="source_row").to_csv(paths["tables"] / "kmeans_metric_sample.csv", index=False)
    rows, models, labels_by_key = [], {}, {}

    def fit(params):
        key = (params["n_clusters"], params["init"], params["n_init"])
        if key in models:
            return key
        started = perf_counter()
        model = KMeans(random_state=seed, algorithm="lloyd", **params)
        labels = model.fit_predict(Z)
        seconds = perf_counter() - started
        result = {**params, "fit_seconds": seconds, "inertia": float(model.inertia_),
                  **measure(Z, labels, sample)}
        result["eligible"] = result["min_cluster_fraction"] >= settings["min_cluster_fraction"]
        rows.append(result)
        models[key], labels_by_key[key] = model, labels
        print(f"K-Means k={key[0]} init={key[1]}: silhouette={result['silhouette']:.4f}, "
              f"smallest cluster={result['min_cluster_fraction']:.2%}", flush=True)
        return key

    started = perf_counter()
    with threadpool_limits(limits=4):
        baseline_key = fit(settings["baseline"])
        for params in ParameterGrid(settings["search"]):
            fit(params)
    total_seconds = perf_counter() - started
    table = pd.DataFrame(rows)
    best = select_best(table, settings["min_cluster_fraction"])
    best_key = (int(best.n_clusters), best["init"], int(best.n_init))
    table.to_csv(paths["tables"] / "kmeans_search.csv", index=False)
    comparison = []
    pca = PCA(n_components=2, random_state=seed).fit(Z)
    visual_rows = np.sort(np.random.default_rng(seed).choice(len(Z), size=min(8000, len(Z)), replace=False))
    projection = pca.transform(Z[visual_rows])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, (version, key) in zip(axes, [("baseline", baseline_key), ("optimized", best_key)]):
        model, labels = models[key], labels_by_key[key]
        row = table.loc[table.n_clusters.eq(key[0]) & table["init"].eq(key[1]) & table.n_init.eq(key[2])].iloc[0].to_dict()
        comparison.append({"version": version, "population": len(df), "metric_sample_size": len(sample), **row})
        profiles(df, features, labels).to_csv(paths["tables"] / f"kmeans_{version}_profiles.csv")
        pd.DataFrame({"source_row": df.index, "cluster": labels}).to_csv(paths["tables"] / f"kmeans_{version}_labels.csv", index=False)
        pipeline = Pipeline([("preprocessing", preprocessing), ("model", model)])
        joblib.dump(pipeline, paths["artifacts"] / f"kmeans_{version}.joblib", compress=3)
        ax.scatter(projection[:, 0], projection[:, 1], c=labels[visual_rows], cmap="tab10", s=5, alpha=.45, rasterized=True)
        centers = pca.transform(model.cluster_centers_)
        ax.scatter(centers[:, 0], centers[:, 1], color="black", marker="X", s=75)
        for cluster, center in enumerate(centers):
            ax.annotate(str(cluster), center, xytext=(5, 5), textcoords="offset points", weight="bold")
        ax.set(title=f"{version.title()} | k={key[0]}", xlabel="Principal component 1", ylabel="Principal component 2")
    fig.suptitle(f"K-Means | full-population fitting | PCA view: {pca.explained_variance_ratio_.sum():.1%} variance")
    fig.savefig(paths["figures"] / "kmeans_pca.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(comparison).to_csv(paths["tables"] / "kmeans_metrics.csv", index=False)
    joblib.dump(pca, paths["artifacts"] / "kmeans_visualization_pca.joblib")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for initialization, subset in table.groupby("init"):
        subset = subset.sort_values("n_clusters")
        axes[0].plot(subset.n_clusters, subset.silhouette, "o-", label=initialization)
        axes[1].plot(subset.n_clusters, subset.inertia, "o-", label=initialization)
    axes[0].set(title="Silhouette on fixed sample | higher is better", xlabel="Number of clusters", ylabel="Silhouette")
    axes[0].legend()
    axes[1].set(title="Full-population inertia | elbow diagnostic", xlabel="Number of clusters", ylabel="Within-cluster squared distance")
    optimal_profiles = profiles(df, features, labels_by_key[best_key])
    axes[2].bar(optimal_profiles.index.astype(str), optimal_profiles.bookings, color="#247c91")
    axes[2].set(title="Optimized cluster sizes", xlabel="Cluster ID", ylabel="Bookings")
    fig.savefig(paths["figures"] / "kmeans_search_sizes.png", dpi=170)
    plt.close(fig)
    save_json(paths["tables"] / "kmeans_metadata.json", {
        **provenance(config, audit, data_path), "features": features,
        "analysis_point": "Descriptive segmentation of supplied booking attributes; no outcome inputs",
        "baseline": settings["baseline"], "best_parameters": {"n_clusters": best_key[0], "init": best_key[1], "n_init": best_key[2]},
        "search_space": settings["search"], "selection": "Highest sampled silhouette among clusters >=1% of population; Davies-Bouldin tie-break",
        "min_cluster_fraction": settings["min_cluster_fraction"], "metric_sample_size": len(sample),
        "davies_bouldin_population": "full eligible population", "fit_population": len(df),
        "search_total_seconds": total_seconds, "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "visualization_sample_size": len(visual_rows), "duplicate_policy": "Retained, matching reusable team loader",
        "outcomes_used_for_optimization": False,
    })
    print(pd.DataFrame(comparison).to_string(index=False))
    return comparison


if __name__ == "__main__":
    run()
