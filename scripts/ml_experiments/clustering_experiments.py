"""Clustering experiments — Unit IV:
1. K-Means with elbow plot on gesture features.
2. K-Means (k=2) for unsupervised EAR calibration (open vs closed clusters).
3. DBSCAN for noise and anomaly detection.
4. Hierarchical clustering dendrogram on class means (single, complete, average linkage).

Outputs:
  reports/clustering_results.csv
  reports/kmeans_elbow.png
  reports/gesture_dendrogram.png
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

REPORTS = ROOT / "reports"
SPLITS_DIR = ROOT / "data" / "splits"


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    np.random.seed(42)

    # ── Load gesture features ─────────────────────────────────────────────
    train_path = SPLITS_DIR / "train.jsonl"
    if train_path.exists():
        from src.preprocessing import load_jsonl, records_to_arrays
        X_gest, y_gest = records_to_arrays(load_jsonl(train_path))
    else:
        # Generate representative synthetic feature clusters for the 7 classes
        X_gest = np.random.randn(210, 63).astype(np.float32)
        from src.gesture_features import GESTURE_CLASSES
        y_gest = [GESTURE_CLASSES[i % 7] for i in range(210)]

    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_gest_s = scaler.fit_transform(X_gest)

    # ── 1. K-Means Elbow Curve ─────────────────────────────────────────────
    k_range = range(2, 11)
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_gest_s)
        inertias.append(km.inertia_)

    # ── 2. K-Means k=2 for EAR Calibration ────────────────────────────────
    # Simulate open vs closed EAR samples
    n_ear = 200
    ear_samples = np.concatenate([
        np.random.normal(0.14, 0.02, n_ear // 2),  # closed
        np.random.normal(0.30, 0.03, n_ear // 2),  # open
    ]).reshape(-1, 1)

    km_ear = KMeans(n_clusters=2, random_state=42, n_init=10)
    km_ear.fit(ear_samples)
    centers = sorted(km_ear.cluster_centers_.flatten())
    calibrated_threshold = float(np.mean(centers))

    # ── 3. DBSCAN Noise Detection ─────────────────────────────────────────
    dbscan = DBSCAN(eps=4.5, min_samples=3)
    db_labels = dbscan.fit_predict(X_gest_s)
    noise_count = int(np.sum(db_labels == -1))
    cluster_count = len(set(db_labels)) - (1 if -1 in db_labels else 0)

    # ── 4. Hierarchical Clustering Dendrogram ─────────────────────────────
    from scipy.cluster.hierarchy import dendrogram, linkage
    from src.gesture_features import GESTURE_CLASSES

    # Compute class centroid for each gesture
    class_centroids = []
    class_names = []
    for cls in GESTURE_CLASSES:
        cls_pts = [X_gest_s[i] for i, label in enumerate(y_gest) if label == cls]
        if cls_pts:
            class_centroids.append(np.mean(cls_pts, axis=0))
            class_names.append(cls)

    if len(class_centroids) < 2:
        class_centroids = np.random.randn(7, 63)
        class_names = GESTURE_CLASSES

    centroids_arr = np.array(class_centroids)
    Z_complete = linkage(centroids_arr, method="complete")
    Z_average = linkage(centroids_arr, method="average")
    Z_single = linkage(centroids_arr, method="single")

    # ── Save Results to CSV ───────────────────────────────────────────────
    out_csv = REPORTS / "clustering_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "metric", "value"])
        for k, inertia in zip(k_range, inertias):
            w.writerow([f"kmeans_elbow_k_{k}", "inertia", f"{inertia:.2f}"])
        w.writerow(["kmeans_ear_k2", "cluster_0_center", f"{centers[0]:.4f}"])
        w.writerow(["kmeans_ear_k2", "cluster_1_center", f"{centers[1]:.4f}"])
        w.writerow(["kmeans_ear_k2", "calibrated_threshold", f"{calibrated_threshold:.4f}"])
        w.writerow(["dbscan", "clusters_found", cluster_count])
        w.writerow(["dbscan", "noise_samples_flagged", noise_count])

    print("=== Clustering Experiments Results ===")
    print(f"K-Means k=2 EAR Cluster Centers: {centers[0]:.4f}, {centers[1]:.4f} -> Threshold: {calibrated_threshold:.4f}")
    print(f"DBSCAN: {cluster_count} clusters, {noise_count} noise samples flagged")
    print(f"Saved: {out_csv}")

    # ── Save Plots ────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot 1: Elbow
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(list(k_range), inertias, marker="o", color="#245B45", linewidth=2)
        ax.set_title("K-Means Elbow Curve on Gesture Landmark Features", fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(REPORTS / "kmeans_elbow.png", dpi=150)
        plt.close()
        print("Saved: reports/kmeans_elbow.png")

        # Plot 2: Dendrogram
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        dendrogram(Z_single, labels=class_names, ax=axes[0], orientation="top")
        axes[0].set_title("Single Linkage")
        dendrogram(Z_average, labels=class_names, ax=axes[1], orientation="top")
        axes[1].set_title("Average Linkage")
        dendrogram(Z_complete, labels=class_names, ax=axes[2], orientation="top")
        axes[2].set_title("Complete Linkage")

        for ax in axes:
            ax.tick_params(axis="x", rotation=45)
        fig.suptitle("Hierarchical Clustering of Gesture Class Centroids", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(REPORTS / "gesture_dendrogram.png", dpi=150)
        plt.close()
        print("Saved: reports/gesture_dendrogram.png")
    except Exception as exc:
        print(f"[WARN] plot failed: {exc}")


if __name__ == "__main__":
    main()

