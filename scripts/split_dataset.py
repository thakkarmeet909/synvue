"""Split gesture dataset by session into train / val / test manifests."""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.gesture_features import GESTURE_CLASSES  # noqa: E402
from src.preprocessing import load_jsonl  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_valid_records() -> list[dict]:
    """Load all records from data/raw/*.jsonl; skip malformed lines."""
    records: list[dict] = []
    for jsonl_file in sorted(RAW_DIR.glob("*.jsonl")):
        for rec in load_jsonl(jsonl_file):
            records.append(rec)
    return records


def _save_split(name: str, records: list[dict]) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLITS_DIR / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _stratified_split(records: list[dict], fractions: list[float], seed: int = RANDOM_SEED) -> list[list[dict]]:
    """Split records into len(fractions) groups, stratified by gesture_label."""
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_class[rec["gesture_label"]].append(rec)

    splits: list[list[dict]] = [[] for _ in fractions]
    for cls_recs in by_class.values():
        shuffled = list(cls_recs)
        rng.shuffle(shuffled)
        n = len(shuffled)
        starts = [0]
        for f in fractions[:-1]:
            starts.append(starts[-1] + max(1, round(f * n)))
        starts.append(n)
        for i in range(len(fractions)):
            splits[i].extend(shuffled[starts[i]:starts[i + 1]])
    return splits


def _print_split_sizes(train: list[dict], val: list[dict], test: list[dict]) -> None:
    all_classes = GESTURE_CLASSES
    header = f"{'class':<30} {'train':>7} {'val':>7} {'test':>7}"
    print(header)
    print("-" * len(header))

    def count(recs: list[dict]) -> dict[str, int]:
        d: dict[str, int] = defaultdict(int)
        for r in recs:
            d[r["gesture_label"]] += 1
        return d

    tc, vc, sc = count(train), count(val), count(test)
    for cls in all_classes:
        print(f"  {cls:<28} {tc.get(cls, 0):>7} {vc.get(cls, 0):>7} {sc.get(cls, 0):>7}")
    print(f"  {'TOTAL':<28} {len(train):>7} {len(val):>7} {len(test):>7}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    records = _load_valid_records()
    if not records:
        print("No records found in data/raw/. Collect data first.")
        sys.exit(1)

    # Group by session
    by_session: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_session[str(rec["session_id"])].append(rec)

    sessions = sorted(by_session.keys())
    n_sessions = len(sessions)

    print(f"Loaded {len(records)} records from {n_sessions} session(s): {sessions}")

    if n_sessions >= 3:
        test_sessions = [sessions[-1]]
        val_sessions = [sessions[-2]]
        train_sessions = sessions[:-2]

        train = [r for s in train_sessions for r in by_session[s]]
        val = [r for s in val_sessions for r in by_session[s]]
        test = [r for s in test_sessions for r in by_session[s]]

        print(f"Session split: train={train_sessions}, val={val_sessions}, test={test_sessions}")

    elif n_sessions == 2:
        train = list(by_session[sessions[0]])
        # Stratified 50/50 val/test from second session
        second = list(by_session[sessions[1]])
        val_half, test_half = _stratified_split(second, [0.5, 0.5])
        val = val_half
        test = test_half
        print(f"2-session split: train=session[{sessions[0]}], val+test=session[{sessions[1]}] (50/50 stratified)")

    else:  # 1 session
        train_split, val_split, test_split = _stratified_split(records, [0.70, 0.15, 0.15])
        train, val, test = train_split, val_split, test_split
        print("Single session: stratified 70/15/15 split")

    _save_split("train", train)
    _save_split("val", val)
    _save_split("test", test)

    print("\nSplit sizes per class:")
    _print_split_sizes(train, val, test)
    print(f"\nManifests saved to {SPLITS_DIR}/")


if __name__ == "__main__":
    main()
