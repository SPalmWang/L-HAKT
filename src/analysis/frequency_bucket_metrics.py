import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.data.dataset_base import iter_sequences
from src.evaluate import _auc


def _train_question_counts(processed_dir: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for seq in iter_sequences(processed_dir / "train.jsonl"):
        for it in seq.get("interactions", []):
            counts[str(it["question_id"])] += 1
    return counts


def _bucket_name(count: int, boundaries: list[int]) -> str:
    low = 0
    for high in boundaries:
        if count < high:
            return f"[{low},{high})"
        low = high
    return f"[{low},inf)"


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compute_bucket_metrics(
    processed_dir: Path,
    predictions_csv: Path,
    output_json: Path,
    output_csv: Path,
    boundaries: list[int],
) -> None:
    train_counts = _train_question_counts(processed_dir)
    rows = _read_predictions(predictions_csv)
    buckets: dict[str, dict[str, Any]] = {}
    for row in rows:
        qid = str(row["question_id"])
        count = int(train_counts.get(qid, 0))
        bucket = _bucket_name(count, boundaries)
        item = buckets.setdefault(bucket, {
            "bucket": bucket,
            "labels": [],
            "scores": [],
            "questions": set(),
            "train_count_sum": 0,
        })
        label = int(float(row["label"]))
        score = float(row["score"])
        item["labels"].append(label)
        item["scores"].append(score)
        item["questions"].add(qid)
        item["train_count_sum"] += count

    out_rows = []
    for bucket in [_bucket_name(b - 1, boundaries) for b in boundaries] + [f"[{boundaries[-1]},inf)"]:
        if bucket not in buckets:
            continue
        item = buckets[bucket]
        labels = np.asarray(item["labels"], dtype=np.int64)
        scores = np.asarray(item["scores"], dtype=np.float64)
        preds = (scores >= 0.5).astype(np.int64)
        out_rows.append({
            "bucket": bucket,
            "interactions": int(labels.size),
            "questions": int(len(item["questions"])),
            "avg_train_count": float(item["train_count_sum"] / max(labels.size, 1)),
            "test_acc": float(np.mean(preds == labels)) if labels.size else 0.0,
            "test_auc": _auc(labels, scores) if labels.size and len(set(labels.tolist())) > 1 else 0.5,
            "test_label_acc": float(np.mean(labels)) if labels.size else 0.0,
            "pred_mean": float(np.mean(scores)) if labels.size else 0.0,
            "pred_std": float(np.std(scores)) if labels.size else 0.0,
        })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "bucket", "interactions", "questions", "avg_train_count", "test_acc", "test_auc",
            "test_label_acc", "pred_mean", "pred_std",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)
    print(json.dumps(out_rows, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute metrics by train question frequency bucket.")
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--boundaries", default="5,20,100")
    args = parser.parse_args()
    boundaries = [int(x) for x in args.boundaries.split(",") if x.strip()]
    if not boundaries or sorted(boundaries) != boundaries:
        raise ValueError(f"boundaries must be sorted positive integers, got {boundaries}")
    output_dir = Path(args.output_dir)
    compute_bucket_metrics(
        Path(args.processed_dir),
        Path(args.predictions_csv),
        output_dir / "frequency_bucket_metrics.json",
        output_dir / "frequency_bucket_metrics.csv",
        boundaries,
    )


if __name__ == "__main__":
    main()
