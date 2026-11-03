# SYNVUE Viva Voce Examination Guide

A comprehensive technical reference for defending SYNVUE in academic project evaluations and vivas.

---

## 1. Computer Vision & Landmark Extraction

### Q: Why MediaPipe Tasks API rather than legacy solutions or Haar cascades?
**Answer**:
- Haar cascades suffer from high false-positive rates under poor lighting and cannot provide 3D facial topology.
- MediaPipe Tasks API (`.task` models) runs on-device neural pipelines optimized for mobile and CPU architectures using TFLite.
- `face_landmarker.task` outputs 478 3D metric landmarks; `hand_landmarker.task` outputs 21 3D landmarks with consistent topological indexing.

### Q: How is the Eye Aspect Ratio (EAR) formulated?
**Answer**:
Using the 6 anatomical landmarks around each eye ($p_1, p_2, p_3, p_4, p_5, p_6$):
$$\text{EAR} = \frac{\|p_2 - p_6\|_2 + \|p_3 - p_5\|_2}{2 \|p_1 - p_4\|_2}$$
- Numerator: measures vertical eye opening via two orthogonal chords.
- Denominator: measures horizontal width.
- Result: scale-invariant scalar that drops from $\sim 0.30$ (open) to $< 0.18$ (closed).

### Q: How do you handle tracking loss and glasses?
**Answer**:
- If facial landmarks cannot be extracted (due to severe occlusion or turning away), the system transitions to `TRACKING_LOST`.
- **Key Safety Invariant**: Tracking loss is **never** counted as closed eyes. The closure timer resets or pauses, preventing false alarms.
- The `UNCERTAIN` zone ($0.18 \le \text{EAR} \le 0.25$) accounts for partial squints and reflections on eyeglass lenses.

---

## 2. Machine Learning & Feature Engineering

### Q: How are the 21 hand landmarks normalized?
**Answer**:
Raw camera coordinates vary with distance and position in the frame. We apply wrist-centric normalization:
1. **Translation**: Shift landmark coordinates so landmark 0 (wrist) is at $(0, 0, 0)$: $\mathbf{p}_i' = \mathbf{p}_i - \mathbf{p}_0$.
2. **Scale Invariance**: Compute maximum Euclidean distance from wrist to any fingertip: $S = \max_i \|\mathbf{p}_i'\|_2$.
3. **Scaling**: Divide all points by $S$: $\mathbf{f}_i = \mathbf{p}_i' / S$.
4. **Dimension**: Flattens to a consistent 63-dimensional feature vector.

### Q: Why split by recording session instead of random frame shuffling?
**Answer**:
- Adjacent video frames in a continuous recording have near-identical hand positions (temporal autocorrelation).
- Random frame splitting causes **severe data leakage**, resulting in artificially inflated test accuracy ($99\%+$) that fails in practical deployment.
- Splitting by **disjoint sessions** tests true out-of-distribution generalization to different camera distances, angles, and lighting.

### Q: Why compare 9 different classifiers?
**Answer**:
We benchmark across algorithmic families on the exact same train/val split:
1. Linear: Logistic Regression (L1 vs L2).
2. Non-parametric / Instance-based: K-Nearest Neighbors ($k=5$).
3. Tree-based: Decision Tree, Random Forest (200 trees), Gradient Boosting, AdaBoost.
4. Probabilistic: Gaussian Naive Bayes.
5. Kernel methods: Support Vector Machine (RBF kernel).
6. Neural Networks: Multi-Layer Perceptron (128-64 hidden units).
- **Selection Rule**: The model with the highest **Validation Macro F1** is saved into `models/gesture_model.pkl`. The test set remains untouched until final reporting.

---

## 3. System Design & Concurrency

### Q: How is real-time performance maintained without GPU acceleration?
**Answer**:
- Frame acquisition runs in a dedicated daemon thread.
- A bounded queue (capacity 2) automatically drops stale frames if inference runs slower than camera FPS.
- Monotonic timestamps (`time.monotonic()`) avoid clock skew and NTP synchronization jumps.
- Landmark feature vector (63 floats) is lightweight, enabling sub-5ms inference on standard CPU.

### Q: What failsafes prevent erroneous gesture actions?
**Answer**:
1. **Confidence Rejection**: Softmax probability $< 0.55 \implies \text{unknown}$.
2. **Temporal Smoothing**: Requires 0.4s continuous hold before firing.
3. **Allowlist Mapping**: Only predefined operations (e.g., pause, confirm, next) can execute.
4. **Action Cooldowns**: Cooldown period (0.5s–2.0s) prevents rapid duplicate firing.
5. **Emergency Stop**: One-click UI killswitch immediately disengages cursor and action hooks.

