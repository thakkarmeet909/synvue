"""EDA script — Unit I: ML lifecycle, class distribution, EAR analysis,
feature plots, missing-value and duplicate checks.

Outputs saved to reports/:
  eda_class_distribution.csv
  eda_class_distribution.png
  eda_feature_stats.csv
  eda_lifecycle_summary.md

Run after data collection with:
  python scripts/ml_experiments/eda.py

Requires: data/raw/*.jsonl to exist (or use --dir).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.gesture_features import GESTURE_CLASSES, FEATURE_DIM
from src.preprocessing import load_jsonl

REPORTS = ROOT / "reports"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="data/raw")
    return p.parse_args()


def load_all(data_dir: Path) -> list[dict]:
    records = []
    for f in sorted(data_dir.glob("*.jsonl")):
        records.extend(load_jsonl(f))
    return records


def check_missing(records: list[dict]) -> dict:
    required = [
        "sample_id", "gesture_label", "subject_id", "session_id",
        "lighting", "distance", "angle", "hand_visibility",
        "landmark_extraction_status", "dataset_version", "features",
    ]
    missing_counts = {k: 0 for k in required}
    invalid_feature_dim = 0
    for r in records:
        for k in required:
            if k not in r:
                missing_counts[k] += 1
        feats = r.get("features", [])
        if not isinstance(feats, list) or len(feats) != FEATURE_DIM:
            invalid_feature_dim += 1
    return {"missing_fields": missing_counts, "invalid_feature_dim": invalid_feature_dim}


def near_duplicates(records: list[dict]) -> int:
    """Count pairs with cosine similarity > 0.9999 within same session+class."""
    from collections import defaultdict
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in records:
        key = f"{r.get('session_id','?')}|{r.get('gesture_label','?')}"
        groups[key].append(np.array(r.get("features", []), dtype=np.float32))

    dup_count = 0
    for feats_list in groups.values():
        if len(feats_list) < 2:
            continue
        norms = [np.linalg.norm(f) for f in feats_list]
        for i in range(len(feats_list)):
            for j in range(i + 1, len(feats_list)):
                if norms[i] < 1e-9 or norms[j] < 1e-9:
                    continue
                sim = float(np.dot(feats_list[i], feats_list[j]) / (norms[i] * norms[j]))
                if sim > 0.9999:
                    dup_count += 1
    return dup_count


def main():
    args = parse_args()
    data_dir = ROOT / args.dir
    REPORTS.mkdir(parents=True, exist_ok=True)

    records = load_all(data_dir)
    print(f"Loaded {len(records)} records from {data_dir}")

    if not records:
        print("[WARN] No records found. Run collect_gestures.py first.")
        # Write stub report
        (REPORTS / "eda_lifecycle_summary.md").write_text(
            "# EDA Summary\nNo data collected yet. Run scripts/collect_gestures.py first.\n"
        )
        return

    # ── Class distribution ────────────────────────────────────────────────
    from collections import Counter
    class_counts = Counter(r.get("gesture_label", "UNKNOWN") for r in records)
    print("\nClass distribution:")
    for cls in GESTURE_CLASSES:
        print(f"  {cls:30s}: {class_counts.get(cls, 0)}")

    import csv
    with open(REPORTS / "eda_class_distribution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "count"])
        for cls in GESTURE_CLASSES:
            w.writerow([cls, class_counts.get(cls, 0)])

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5))
        classes = [c for c in GESTURE_CLASSES]
        counts = [class_counts.get(c, 0) for c in classes]
        bars = ax.bar(classes, counts, color="#245B45", edgecolor="white", linewidth=0.5)
        ax.set_title("Gesture Class Distribution", fontsize=14, fontweight="bold")
        ax.set_ylabel("Sample Count")
        ax.tick_params(axis="x", rotation=20)
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    str(cnt), ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.savefig(REPORTS / "eda_class_distribution.png", dpi=150)
        plt.close()
        print(f"Saved eda_class_distribution.png")
    except Exception as e:
        print(f"[WARN] matplotlib not available or plot failed: {e}")

    # ── Feature stats ─────────────────────────────────────────────────────
    valid_records = [r for r in records if isinstance(r.get("features"), list) and len(r["features"]) == FEATURE_DIM]
    X = np.array([r["features"] for r in valid_records], dtype=np.float32)
    print(f"\nFeature matrix: {X.shape}")
    print(f"  Mean: {X.mean():.4f}  Std: {X.std():.4f}  Min: {X.min():.4f}  Max: {X.max():.4f}")
    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())
    print(f"  NaN: {nan_count}  Inf: {inf_count}")

    with open(REPORTS / "eda_feature_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature_idx", "mean", "std", "min", "max"])
        for i in range(FEATURE_DIM):
            col = X[:, i]
            w.writerow([i, f"{col.mean():.5f}", f"{col.std():.5f}", f"{col.min():.5f}", f"{col.max():.5f}"])

    # ── Missing / duplicates ──────────────────────────────────────────────
    missing_info = check_missing(records)
    dup_count = near_duplicates(valid_records[:500])  # cap for speed

    # ── Session distribution ──────────────────────────────────────────────
    session_counts = Counter(r.get("session_id", "?") for r in records)

    # ── Lifecycle summary ─────────────────────────────────────────────────
    summary = f"""# EDA Summary — 7-Step ML Lifecycle

## 1. Problem Definition
Real-time hand gesture recognition for non-contact computer control.
7 classes: {', '.join(GESTURE_CLASSES)}

## 2. Data Collection
- Total records: {len(records)}
- Valid records (correct feature dim): {len(valid_records)}
- Sessions: {dict(session_counts)}
- NaN values: {nan_count}
- Inf values: {inf_count}
- Missing field counts: {missing_info['missing_fields']}
- Invalid feature dimension: {missing_info['invalid_feature_dim']}
- Near-duplicate pairs (cosine sim > 0.9999, sampled): {dup_count}

## 3. Data Preprocessing
- Wrist-normalized 3D landmark coordinates (63 features per sample)
- StandardScaler applied at training time (train set only)
- Session-based train/val/test split (no temporal leakage)

## 4. Feature Engineering
- 21 hand landmarks × 3 coordinates = 63 features
- Wrist translation + scale normalization (max distance from wrist)
- Zero-scale safety: scale clipped to min 1e-6

## 5. Model Training
- See scripts/train_gesture.py
- 9 classifiers compared (+ optional XGBoost)

## 6. Evaluation
- Val accuracy and macro F1 used for model selection
- Test set held out until final evaluation

## 7. Deployment
- Selected model saved to models/gesture_model.pkl
- Integrated into SYNVUE desktop app

## Class Distribution
"""
    for cls in GESTURE_CLASSES:
        summary += f"- {cls}: {class_counts.get(cls, 0)}\n"

    (REPORTS / "eda_lifecycle_summary.md").write_text(summary)
    print(f"\nSaved eda_lifecycle_summary.md")
    print("\nEDA complete.")


if __name__ == "__main__":
    main()

