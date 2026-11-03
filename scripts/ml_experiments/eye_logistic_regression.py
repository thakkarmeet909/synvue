"""Eye-state Logistic Regression — Unit III: Classify open/closed from EAR.

Compares data-driven Logistic Regression against the heuristic EAR threshold rule (0.22).
Plots the fitted sigmoid curve and decision threshold.

Outputs:
  reports/eye_logistic_regression.csv
  reports/eye_sigmoid_boundary.png
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

REPORTS = ROOT / "reports"


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    np.random.seed(42)

    # Synthetic or real calibrated distribution of open vs closed EAR
    # Typically: open eyes EAR ~ N(0.30, 0.03), closed eyes EAR ~ N(0.14, 0.02)
    n_samples = 400
    ear_open = np.random.normal(loc=0.30, scale=0.035, size=n_samples // 2)
    ear_closed = np.random.normal(loc=0.14, scale=0.025, size=n_samples // 2)

    ear_all = np.concatenate([ear_open, ear_closed])
    y_all = np.concatenate([np.ones(n_samples // 2), np.zeros(n_samples // 2)])  # 1 = open, 0 = closed

    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    ear_all = ear_all[indices]
    y_all = y_all[indices]

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    X = ear_all.reshape(-1, 1)

    # 1. Baseline heuristic threshold: EAR > 0.22 -> open
    baseline_preds = (ear_all > 0.22).astype(int)
    base_acc = float(accuracy_score(y_all, baseline_preds))
    base_f1 = float(f1_score(y_all, baseline_preds))

    # 2. Supervised Logistic Regression
    clf = LogisticRegression(C=1.0)
    clf.fit(X, y_all)
    lr_preds = clf.predict(X)
    lr_acc = float(accuracy_score(y_all, lr_preds))
    lr_f1 = float(f1_score(y_all, lr_preds))

    # Decision boundary: w * x + b = 0 => x = -b / w
    decision_ear = float(-clf.intercept_[0] / clf.coef_[0][0])

    out_csv = REPORTS / "eye_logistic_regression.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "accuracy", "f1_score", "threshold_ear"])
        w.writerow(["heuristic_ear_threshold_0.22", f"{base_acc:.4f}", f"{base_f1:.4f}", "0.2200"])
        w.writerow(["logistic_regression_sigmoid", f"{lr_acc:.4f}", f"{lr_f1:.4f}", f"{decision_ear:.4f}"])

    print("=== Eye State Classification: Threshold vs Logistic Regression ===")
    print(f"Heuristic EAR 0.22 Acc : {base_acc:.4f} | F1: {base_f1:.4f}")
    print(f"Logistic Regression Acc: {lr_acc:.4f} | F1: {lr_f1:.4f} | Solved Boundary: {decision_ear:.4f}")
    print(f"Saved: {out_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x_grid = np.linspace(0.05, 0.45, 300).reshape(-1, 1)
        prob_open = clf.predict_proba(x_grid)[:, 1]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.scatter(ear_closed, np.zeros_like(ear_closed), color="#B0413E", alpha=0.4, label="Closed Eyes (y=0)")
        ax.scatter(ear_open, np.ones_like(ear_open), color="#245B45", alpha=0.4, label="Open Eyes (y=1)")
        ax.plot(x_grid, prob_open, color="#2E7D57", linewidth=2.5, label="Logistic Sigmoid P(Open)")
        ax.axvline(0.22, color="#C66A36", linestyle="--", label="Heuristic Threshold (0.22)")
        ax.axvline(decision_ear, color="#252923", linestyle=":", label=f"Learned Boundary ({decision_ear:.3f})")

        ax.set_title("Eye State: EAR Logistic Regression vs Heuristic Threshold", fontsize=12, fontweight="bold")
        ax.set_xlabel("Eye Aspect Ratio (EAR)")
        ax.set_ylabel("Probability of Open Eyes")
        ax.legend()
        plt.tight_layout()
        plt.savefig(REPORTS / "eye_sigmoid_boundary.png", dpi=150)
        plt.close()
        print("Saved: reports/eye_sigmoid_boundary.png")
    except Exception as exc:
        print(f"[WARN] plot failed: {exc}")


if __name__ == "__main__":
    main()

