"""Validate gesture dataset JSONL files in data/raw/ and produce a report."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.gesture_features import FEATURE_DIM, GESTURE_CLASSES  # noqa: E402

REQUIRED_KEYS = {
    "sample_id",
    "gesture_label",
    "subject_id",
    "session_id",
    "lighting",
    "distance",
    "angle",
    "hand_visibility",
    "landmark_extraction_status",
    "dataset_version",
    "features",
}
SIMILARITY_THRESHOLD = 0.9999
MIN_SAMPLES_PER_CLASS = 50


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _has_nan_or_inf(features: list[float]) -> bool:
    return any(math.isnan(v) or math.isinf(v) for v in features)


def validate_record(record: dict) -> tuple[bool, str]:
    """Return (is_valid, reason). reason is '' when valid."""
    missing = REQUIRED_KEYS - set(record.keys())
    if missing:
        return False, f"Missing keys: {sorted(missing)}"

    label = record["gesture_label"]
    if label not in GESTURE_CLASSES:
        return False, f"Unknown gesture_label: {label!r}"

    features = record["features"]
    if not isinstance(features, list):
        return False, "features is not a list"
    if len(features) != FEATURE_DIM:
        return False, f"features length {len(features)} != {FEATURE_DIM}"
    if not all(isinstance(v, (int, float)) for v in features):
        return False, "features contains non-numeric values"
    if _has_nan_or_inf(features):
        return False, "features contains NaN or Inf"

    return True, ""


def count_near_duplicates(groups: dict[tuple, list[list[float]]]) -> int:
    """Count records flagged as near-duplicates (cosine sim > threshold)."""
    flagged = 0
    for features_list in groups.values():
        n = len(features_list)
        for i in range(n):
            for j in range(i + 1, n):
                if _cosine_similarity(features_list[i], features_list[j]) > SIMILARITY_THRESHOLD:
                    flagged += 1
    return flagged


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate gesture dataset JSONL files.")
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "raw",
                        help="Directory containing .jsonl files")
    args = parser.parse_args()

    jsonl_dir: Path = args.dir
    jsonl_files = sorted(jsonl_dir.glob("*.jsonl"))

    total = 0
    valid_count = 0
    invalid_records: list[dict] = []
    class_dist: dict[str, int] = defaultdict(int)
    session_dist: dict[str, int] = defaultdict(int)
    # key: (session_id, gesture_label) → list of feature vectors
    dup_groups: dict[tuple, list[list[float]]] = defaultdict(list)

    for jsonl_file in jsonl_files:
        with open(jsonl_file, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    invalid_records.append({
                        "file": str(jsonl_file.name),
                        "line": line_no,
                        "reason": f"JSON decode error: {exc}",
                    })
                    continue

                ok, reason = validate_record(record)
                if ok:
                    valid_count += 1
                    class_dist[record["gesture_label"]] += 1
                    session_dist[str(record["session_id"])] += 1
                    key = (str(record["session_id"]), record["gesture_label"])
                    dup_groups[key].append(record["features"])
                else:
                    invalid_records.append({
                        "file": str(jsonl_file.name),
                        "line": line_no,
                        "reason": reason,
                        "sample_id": record.get("sample_id", "<unknown>"),
                    })

    dup_count = count_near_duplicates(dup_groups)

    # --- determine pass/fail ---
    classes_ok = all(class_dist.get(cls, 0) >= MIN_SAMPLES_PER_CLASS for cls in GESTURE_CLASSES)

    # --- build report ---
    report = {
        "total_records": total,
        "valid_records": valid_count,
        "invalid_records": len(invalid_records),
        "class_distribution": dict(class_dist),
        "session_distribution": dict(session_dist),
        "near_duplicate_count": dup_count,
        "invalid_details": invalid_records[:100],  # cap for readability
        "pass": classes_ok,
        "min_samples_per_class_required": MIN_SAMPLES_PER_CLASS,
        "classes_missing_quota": [
            cls for cls in GESTURE_CLASSES
            if class_dist.get(cls, 0) < MIN_SAMPLES_PER_CLASS
        ],
    }

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # --- print report ---
    print("=" * 60)
    print("GESTURE DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Files scanned : {len(jsonl_files)}")
    print(f"Total records : {total}")
    print(f"Valid records : {valid_count}")
    print(f"Invalid records: {len(invalid_records)}")
    print()
    print("Class distribution:")
    for cls in GESTURE_CLASSES:
        cnt = class_dist.get(cls, 0)
        flag = "" if cnt >= MIN_SAMPLES_PER_CLASS else "  *** BELOW QUOTA ***"
        print(f"  {cls:<30} {cnt:>6}{flag}")
    print()
    print("Session distribution:")
    for sess, cnt in sorted(session_dist.items()):
        print(f"  {sess:<20} {cnt:>6} records")
    print()
    print(f"Near-duplicate pairs flagged (cosine > {SIMILARITY_THRESHOLD}): {dup_count}")
    print()
    if invalid_records:
        print("Sample invalid records (first 5):")
        for rec in invalid_records[:5]:
            print(f"  {rec}")
        print()
    print(f"Report saved to: {report_path}")
    print()
    if classes_ok:
        print("RESULT: PASS — all classes have >= 50 samples.")
    else:
        missing = report["classes_missing_quota"]
        print(f"RESULT: FAIL — classes below quota: {missing}")

    sys.exit(0 if classes_ok else 1)


if __name__ == "__main__":
    main()
