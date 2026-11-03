"""Full training pipeline: train multiple classifiers, select best by val accuracy."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.gesture_features import FEATURE_DIM, GESTURE_CLASSES  # noqa: E402
from src.preprocessing import load_jsonl, records_to_arrays  # noqa: E402

SPLITS_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"


def build_models() -> dict:
    models = {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, multi_class="multinomial", solver="lbfgs"),
        "KNeighborsClassifier": KNeighborsClassifier(n_neighbors=5),
        "DecisionTreeClassifier": DecisionTreeClassifier(max_depth=10),
        "GaussianNB": GaussianNB(),
        "SVC": SVC(kernel="rbf", probability=True, C=10),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=200, random_state=42),
        "AdaBoostClassifier": AdaBoostClassifier(n_estimators=100, random_state=42),
        "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=150, random_state=42),
        "MLPClassifier": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
    }
    try:
        from xgboost import XGBClassifier  # type: ignore
        models["XGBClassifier"] = XGBClassifier(
            n_estimators=150,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
        )
    except ImportError:
        print("XGBoost not available — skipping.")
    return models


def main() -> None:
    # --- load splits ---
    train_path = SPLITS_DIR / "train.jsonl"
    val_path = SPLITS_DIR / "val.jsonl"
    for p in (train_path, val_path):
        if not p.exists():
            print(f"Missing split file: {p}. Run split_dataset.py first.")
            sys.exit(1)

    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)

    if not train_records:
        print("train.jsonl is empty. Collect and split data first.")
        sys.exit(1)
    if not val_records:
        print("val.jsonl is empty. Collect and split data first.")
        sys.exit(1)

    X_train_raw, y_train_str = records_to_arrays(train_records)
    X_val_raw, y_val_str = records_to_arrays(val_records)

    print(f"Train: {X_train_raw.shape[0]} samples | Val: {X_val_raw.shape[0]} samples")

    # --- label encode ---
    le = LabelEncoder()
    le.fit(GESTURE_CLASSES)
    y_train = le.transform(y_train_str)
    y_val = le.transform(y_val_str)

    # --- scale ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)

    # --- train & evaluate ---
    models = build_models()
    val_results: dict[str, dict[str, float]] = {}
    col_w = 32

    print()
    print(f"{'Model':<{col_w}} {'Val Acc':>10} {'Val F1':>10}")
    print("-" * (col_w + 22))

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        acc = float(accuracy_score(y_val, preds))
        f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        val_results[name] = {"accuracy": acc, "f1_macro": f1}
        print(f"{name:<{col_w}} {acc:>10.4f} {f1:>10.4f}")

    # --- select best ---
    best_name = max(val_results, key=lambda k: val_results[k]["accuracy"])
    best_model = models[best_name]
    best_acc = val_results[best_name]["accuracy"]

    print()
    print(f"Selected: {best_name} with val_accuracy={best_acc:.4f}")

    # --- save bundle ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "scaler": scaler,
        "label_encoder": le,
        "version": "v1",
        "selected_by": "val_accuracy",
        "val_results": val_results,
        "feature_dim": FEATURE_DIM,
        "classes": list(le.classes_),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    out_path = MODELS_DIR / "gesture_model.pkl"
    joblib.dump(bundle, out_path)
    print(f"Model bundle saved to {out_path}")


if __name__ == "__main__":
    main()
