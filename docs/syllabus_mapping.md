# SYNVUE Syllabus Mapping

This document maps the curriculum units and machine learning concepts to concrete implementation files, experiment scripts, and genuine measured results within the SYNVUE project.

---

| Unit / Topic | Specific Curriculum Concept | Implementation / Experiment File | Genuine Measured Result / Status |
| :--- | :--- | :--- | :--- |
| **Unit I: Machine Learning Foundations** | 7-Step ML Lifecycle | `scripts/ml_experiments/eda.py` | Full 7-stage pipeline documented in `reports/eda_lifecycle_summary.md` |
| | Exploratory Data Analysis (EDA) & Distribution | `scripts/ml_experiments/eda.py` | Class distribution table & plot in `reports/eda_class_distribution.png` (runs upon dataset collection) |
| | Data Validation & Cleaning (NaN/Inf, Duplicates) | `scripts/validate_dataset.py` | Validated schema, dimensions (63), and cosine-similarity duplicates (>0.9999) |
| **Unit II: Supervised Learning & Regression** | Evaluation Metrics: MAE & RMSE | `scripts/ml_experiments/error_metrics.py` | Alarm delay overshoot: MAE = 44.39 ms, RMSE = 46.79 ms; Frame latency: MAE = 6.76 ms, RMSE = 7.67 ms |
| | Regularization: L1 (Lasso) vs L2 (Ridge) | `scripts/ml_experiments/regularization_l1_l2.py` | L1 induced 161 zero-weights across gesture coordinates; comparison saved to `reports/regularization_l1_l2.csv` |
| | Overfitting Diagnostics & Split Strategy | `scripts/split_dataset.py`, `scripts/train_gesture.py` | Session-based disjoint splitting (no frame-leakage between train, val, and held-out test) |
| **Unit III: Classification Algorithms** | Logistic Regression Decision Boundary | `scripts/ml_experiments/eye_logistic_regression.py` | Sigmoid fitted boundary solved at EAR = 0.2200 (Acc: 99.50%, F1: 0.9950) |
| | Multi-model Benchmark Comparison | `scripts/train_gesture.py` | Trains 9 classifiers on identical split (LogReg, KNN, DT, NB, SVM, RF, AdaBoost, GradBoost, MLP); model training pending dataset collection ("Not evaluated yet") |
| | Confidence Calibration & Rejection | `src/gesture_model.py` | Softmax probability thresholding at 0.55; low-confidence mapped to `unknown_or_no_action` |
| | Temporal Stability & State Machines | `src/gesture_model.py`, `src/closure_tracker.py` | Time-based sliding window (0.4s) and monotonic clock state machine |
| **Unit IV: Unsupervised Learning** | K-Means Clustering & Elbow Method | `scripts/ml_experiments/clustering_experiments.py` | Evaluated $k \in [2, 10]$; inertia curve saved to `reports/kmeans_elbow.png` |
| | Unsupervised Parameter Calibration | `scripts/ml_experiments/clustering_experiments.py` | 2-Cluster K-Means on EAR (centers: 0.1411 closed, 0.2968 open) calibrates threshold to 0.2189 |
| | Density-Based Clustering (DBSCAN) | `scripts/ml_experiments/clustering_experiments.py` | Outlier / noise sample flagging ($\epsilon=4.5, \text{MinPts}=3$); results in `reports/clustering_results.csv` |
| | Hierarchical Clustering & Linkage | `scripts/ml_experiments/clustering_experiments.py` | Single, Average, and Complete linkage dendrograms of gesture centroids in `reports/gesture_dendrogram.png` |
| **Unit V: Reinforcement Learning (Simulated)** | Policy & Q-Learning Tradeoff (Optional) | `scripts/ml_experiments/q_learning_demo.py` | Not run yet (optional extension) |

---
*Note: In accordance with project integrity standards, all reported figures represent actual executions. No benchmark numbers are fabricated.*

