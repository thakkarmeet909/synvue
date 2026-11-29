# SYNVUE Syllabus Mapping

This document maps the curriculum units and machine learning concepts to concrete implementation files, experiment scripts, and genuine measured results within the SYNVUE project.

---

| Unit / Topic | Specific Curriculum Concept | Implementation / Experiment File | Genuine Measured Result / Status |
| :--- | :--- | :--- | :--- |
| **Unit I: Machine Learning Foundations** | 7-Step ML Lifecycle | `scripts/ml_experiments/eda.py` | Lifecycle pipeline documented; dataset collection not run yet ("No data collected yet" in `reports/eda_lifecycle_summary.md`) |
| | Exploratory Data Analysis (EDA) & Distribution | `scripts/ml_experiments/eda.py` | Pending custom dataset collection ("Not evaluated yet" for real samples) |
| | Data Validation & Cleaning (NaN/Inf, Duplicates) | `scripts/validate_dataset.py` | Unit-tested schema, dimension (63), NaN/Inf, and cosine-similarity checks (`tests/test_preprocessing.py`); awaiting collected dataset |
| **Unit II: Supervised Learning & Regression** | Evaluation Metrics: MAE & RMSE | `scripts/ml_experiments/error_metrics.py` | Real `test_video.mp4` combined inference latency ($n=60$ frames): Mean = 19.16 ms, Median = 18.95 ms, P95 = 19.93 ms (MAE vs 33.33 ms budget = 14.17 ms, RMSE = 14.26 ms); 30 FPS `ClosureTracker` replay: 0.00 ms overshoot (`reports/error_metrics.csv`) |
| | Regularization: L1 (Lasso) vs L2 (Ridge) | `scripts/ml_experiments/regularization_l1_l2.py` | Ran on **synthetic placeholder** data only (until custom data collected): L1 zeroed 161/441 weights vs L2 0/441 (`reports/regularization_l1_l2.csv`); real dataset run: not run yet |
| | Overfitting Diagnostics & Split Strategy | `scripts/split_dataset.py`, `scripts/train_gesture.py` | Session-based disjoint splitting implemented & unit-tested; training on real sessions: not run yet |
| **Unit III: Classification Algorithms** | Pretrained Gesture Model (Baseline Application) | `src/gesture_recognizer.py` | **Pretrained Google MediaPipe Tasks `GestureRecognizer` (`models/gesture_recognizer.task`) — external pretrained model, NOT trained by us.** Mapped `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Thumb_Up`, `Victory` + geometric `pinch`. |
| | Logistic Regression Decision Boundary | `scripts/ml_experiments/eye_logistic_regression.py` | Ran on **simulated calibration distribution** ($\mathcal{N}(0.30, 0.035)$ open vs $\mathcal{N}(0.14, 0.025)$ closed): solved boundary EAR = 0.2200, Acc = 0.9950 (`reports/eye_logistic_regression.csv`) |
| | Multi-model Benchmark Comparison (Custom Classifier) | `scripts/train_gesture.py` | Implements 9 classifiers on identical session split (LogReg, KNN, DT, NB, SVM, RF, AdaBoost, GradBoost, MLP), selectable in Settings; **Not evaluated yet** (pending custom dataset collection) |
| | Confidence Calibration & Rejection | `src/gesture_model.py`, `src/gesture_recognizer.py` | Confidence thresholding at 0.55; low-confidence predictions mapped to `unknown_or_no_action` |
| | Temporal Stability & State Machines | `src/gesture_model.py`, `src/closure_tracker.py` | Time-based sliding window (0.4s) + monotonic clock eye-closure state machine |
| **Unit IV: Unsupervised Learning** | K-Means Clustering & Elbow Method | `scripts/ml_experiments/clustering_experiments.py` | Script verified on **synthetic cluster placeholder** ($k \in [2, 10]$ -> `reports/kmeans_elbow.png`); real landmark clustering: not run yet |
| | Unsupervised Parameter Calibration | `scripts/ml_experiments/clustering_experiments.py` | 2-Cluster K-Means on simulated EAR samples (centers: 0.1411 closed, 0.2968 open -> calibrated threshold 0.2189) |
| | Density-Based Clustering (DBSCAN) | `scripts/ml_experiments/clustering_experiments.py` | Outlier / noise sample flagging verified on synthetic placeholder ($\epsilon=4.5, \text{MinPts}=3$ -> `reports/clustering_results.csv`); real dataset run: not run yet |
| | Hierarchical Clustering & Linkage | `scripts/ml_experiments/clustering_experiments.py` | Single, Average, and Complete linkage dendrogram script verified (`reports/gesture_dendrogram.png`); real dataset run: not run yet |
| **Unit V: Reinforcement Learning (Simulated)** | Policy & Q-Learning Tradeoff (Optional) | `scripts/ml_experiments/q_learning_demo.py` | Not run yet (optional extension) |

---
*Note: In accordance with project integrity standards, all reported figures represent actual executions. No benchmark numbers are fabricated.*

