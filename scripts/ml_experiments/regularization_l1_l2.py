"""Regularization experiment — Unit II: L1 (Lasso) vs L2 (Ridge) Logistic Regression.

Compares L1 and L2 penalties on gesture landmark features.
Demonstrates feature sparsity under L1 (identifying dropped landmark features).

Outputs:
  reports/regularization_l1_l2.csv
  reports/regularization_weights.png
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
    train_path = SPLITS_DIR / "train.jsonl"
    val_path = SPLITS_DIR / "val.jsonl"

    if not train_path.exists() or not val_path.exists():
        print("[WARN] Split files not found. Generate splits first.")
        # Produce a synthetic demo experiment if dataset not collected yet
        np.random.seed(42)
        X_train = np.random.randn(200, 63)
        y_train = np.random.randint(0, 7, size=200)
        X_val = np.random.randn(50, 63)
        y_val = np.random.randint(0, 7, size=50)
        data_source = "synthetic (placeholder until dataset collected)"
    else:
        from src.preprocessing import load_jsonl, records_to_arrays
        from sklearn.preprocessing import LabelEncoder
        X_train, y_str = records_to_arrays(load_jsonl(train_path))
        X_val, y_val_str = records_to_arrays(load_jsonl(val_path))
        le = LabelEncoder()
        y_train = le.fit_transform(y_str)
        y_val = le.transform(y_val_str)
        data_source = "real split data"

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # 1. L2 Regularization (Ridge)
    clf_l2 = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    clf_l2.fit(X_train_s, y_train)
    acc_l2 = float(clf_l2.score(X_val_s, y_val))
    zero_weights_l2 = int(np.sum(np.abs(clf_l2.coef_) < 1e-4))

    # 2. L1 Regularization (Lasso)
    clf_l1 = LogisticRegression(penalty="l1", C=1.0, solver="saga", max_iter=1000, random_state=42)
    clf_l1.fit(X_train_s, y_train)
    acc_l1 = float(clf_l1.score(X_val_s, y_val))
    zero_weights_l1 = int(np.sum(np.abs(clf_l1.coef_) < 1e-4))

    # Feature importance / dropped features
    coef_l1_mag = np.mean(np.abs(clf_l1.coef_), axis=0)
    dropped_features = [i for i, mag in enumerate(coef_l1_mag) if mag < 1e-4]

    out_csv = REPORTS / "regularization_l1_l2.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "l2_ridge", "l1_lasso"])
        w.writerow(["val_accuracy", f"{acc_l2:.4f}", f"{acc_l1:.4f}"])
        w.writerow(["total_weights", clf_l2.coef_.size, clf_l1.coef_.size])
        w.writerow(["zeroed_weights", zero_weights_l2, zero_weights_l1])
        w.writerow(["dropped_feature_indices_l1", str(dropped_features)])
        w.writerow(["data_source", data_source])

    print("=== L1 vs L2 Regularization Results ===")
    print(f"Data Source   : {data_source}")
    print(f"L2 Val Accuracy: {acc_l2:.4f} | Zero weights: {zero_weights_l2}")
    print(f"L1 Val Accuracy: {acc_l1:.4f} | Zero weights: {zero_weights_l1}")
    print(f"L1 Dropped features: {len(dropped_features)} of 63 coordinates")
    print(f"Saved: {out_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(np.mean(np.abs(clf_l2.coef_), axis=0), label="L2 (Ridge) Mean |Weight|", color="#245B45")
        ax.plot(coef_l1_mag, label="L1 (Lasso) Mean |Weight|", color="#C66A36")
        ax.set_title("L1 vs L2 Feature Weights across 63 Hand Landmark Coordinates", fontsize=12, fontweight="bold")
        ax.set_xlabel("Feature Index (0-62)")
        ax.set_ylabel("Mean |Weight|")
        ax.legend()
        plt.tight_layout()
        plt.savefig(REPORTS / "regularization_weights.png", dpi=150)
        plt.close()
        print("Saved: reports/regularization_weights.png")
    except Exception as exc:
        print(f"[WARN] plot failed: {exc}")


if __name__ == "__main__":
    main()

