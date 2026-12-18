"""Search DBSCAN settings and save cluster metrics, profiles and a PCA plot."""

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.clustering.dbscan_baseline import prepare_features


def main():
    """Search eps and min_samples using unsupervised cluster scores."""
    root = Path(__file__).resolve().parents[2]
    features = prepare_features()
    scaled = StandardScaler().fit_transform(features)
    unique, inverse, counts = np.unique(
        scaled, axis=0, return_inverse=True, return_counts=True
    )

    rng = np.random.default_rng(42)
    sample = rng.choice(len(scaled), size=min(5000, len(scaled)), replace=False)
    rows = []

    for eps, min_samples in product([0.5, 0.75, 1.0, 1.25, 1.5], [5, 10, 20]):
        model = DBSCAN(
            eps=eps, min_samples=min_samples, algorithm="ball_tree", n_jobs=1
        )
        start = perf_counter()
        model.fit(unique, sample_weight=counts)
        fit_seconds = perf_counter() - start
        labels = model.labels_[inverse]

        if (eps, min_samples) == (1.25, 20):
            labeled = features.assign(Cluster=labels)
            groups = labeled.groupby("Cluster")
            profiles = groups[features.columns.tolist()].mean()
            profiles.insert(0, "Bookings", groups.size())
            profiles.insert(1, "Percentage", 100 * profiles["Bookings"] / len(labels))
            profiles = profiles.sort_values("Bookings", ascending=False)

            tables_dir = root / "outputs/tables"
            tables_dir.mkdir(parents=True, exist_ok=True)
            profiles.to_csv(tables_dir / "dbscan_phase2_tuned_profiles.csv")
            print("\nTuned cluster profiles (-1 = noise):")
            print(profiles.round(2).to_string())
            pca = PCA(n_components=2, svd_solver="full")
            coords = pca.fit_transform(scaled)
            variance_pct = 100 * pca.explained_variance_ratio_.sum()

            # Plot the fixed sample and show all noise points for visibility.
            plotted = sample[labels[sample] != -1]
            noise = labels == -1

            fig, ax = plt.subplots(figsize=(9, 6))
            for cluster in np.unique(labels[plotted]):
                points = plotted[labels[plotted] == cluster]
                ax.scatter(
                    coords[points, 0], coords[points, 1],
                    s=10, alpha=0.65, label=f"Cluster {cluster}",
                )

            ax.scatter(
                coords[noise, 0], coords[noise, 1],
                s=18, c="black", marker="x", alpha=0.65, label="Noise",
            )
            ax.set(
                title=f"Tuned DBSCAN | PCA explained variance: {variance_pct:.2f}%",
                xlabel="Principal component 1",
                ylabel="Principal component 2",
            )
            ax.legend(markerscale=1.4, fontsize=8, ncol=2)
            fig.tight_layout()

            figure = root / "outputs/figures/dbscan_phase2_tuned_pca.png"
            figure.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(figure, dpi=180)
            plt.close(fig)
            print(f"Saved: {figure.relative_to(root)}")

        non_noise = labels != -1
        sizes = pd.Series(labels[non_noise]).value_counts()
        scored = sample[non_noise[sample]]
        scored_labels = labels[scored]
        scored_clusters = np.unique(scored_labels).size
        metrics_defined = 2 <= scored_clusters < len(scored)

        rows.append({
            "eps": eps,
            "min_samples": min_samples,
            "clusters": len(sizes),
            "noise_pct": 100 * (~non_noise).mean(),
            "smallest_cluster": int(sizes.min()) if len(sizes) else 0,
            "largest_cluster_pct": 100 * sizes.max() / len(labels) if len(sizes) else 0,
            "metric_rows": len(scored),
            "metric_clusters": scored_clusters,
            "silhouette": (
                silhouette_score(scaled[scored], scored_labels)
                if metrics_defined else np.nan
            ),
            "davies_bouldin": (
                davies_bouldin_score(scaled[scored], scored_labels)
                if metrics_defined else np.nan
            ),
            "fit_seconds": fit_seconds,
        })
        print(f"Finished eps={eps}, min_samples={min_samples}", flush=True)

    results = pd.DataFrame(rows).sort_values(
        ["silhouette", "davies_bouldin"], ascending=[False, True], na_position="last"
    )
    output = root / "outputs/tables/dbscan_phase2_search.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results.round(4).to_string(index=False))
    print(f"Saved: {output.relative_to(root)}")


if __name__ == "__main__":
    main()