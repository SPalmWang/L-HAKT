import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _train_counts(source_dir: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for seq in _read_jsonl(source_dir / "train.jsonl"):
        for it in seq.get("interactions", []):
            counts[str(it["question_id"])] += 1
    return counts


def _filter_rows(
    rows: list[dict[str, Any]],
    drop_qids: set[str],
    min_seq_len: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out = []
    removed_interactions = 0
    dropped_sequences = 0
    for seq in rows:
        interactions = [
            it for it in seq.get("interactions", [])
            if str(it.get("question_id")) not in drop_qids
        ]
        removed_interactions += len(seq.get("interactions", [])) - len(interactions)
        if len(interactions) < min_seq_len:
            dropped_sequences += 1
            continue
        row = dict(seq)
        row["interactions"] = interactions
        out.append(row)
    return out, {
        "removed_interactions": removed_interactions,
        "dropped_sequences": dropped_sequences,
        "kept_sequences": len(out),
    }


def filter_low_count_questions(
    source_dir: Path,
    output_dir: Path,
    min_train_count: int,
    min_seq_len: int,
) -> None:
    counts = _train_counts(source_dir)
    drop_qids = {qid for qid, count in counts.items() if count < min_train_count}
    if not drop_qids:
        raise ValueError(f"No questions have train_count < {min_train_count}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_report: dict[str, dict[str, int]] = {}
    all_rows = []
    splits = ["train", "test"]
    if (source_dir / "valid.jsonl").exists():
        splits.insert(1, "valid")
    for split in splits:
        rows = _read_jsonl(source_dir / f"{split}.jsonl")
        filtered, report = _filter_rows(rows, drop_qids, min_seq_len)
        _write_jsonl(output_dir / f"{split}.jsonl", filtered)
        split_report[split] = report
        all_rows.extend(filtered)

    _write_jsonl(output_dir / "sequences.jsonl", all_rows)
    train_rows = _read_jsonl(output_dir / "train.jsonl")
    train_interactions = [it for seq in train_rows for it in seq.get("interactions", [])]
    all_interactions = [it for seq in all_rows for it in seq.get("interactions", [])]
    _write_jsonl(output_dir / "train_interactions.jsonl", train_interactions)
    _write_jsonl(output_dir / "interactions.jsonl", all_interactions)

    q2c = json.loads((source_dir / "q2c.json").read_text(encoding="utf-8"))
    q2c = {str(qid): vals for qid, vals in q2c.items() if str(qid) not in drop_qids}
    (output_dir / "q2c.json").write_text(json.dumps(q2c, ensure_ascii=False, indent=2), encoding="utf-8")

    questions = json.loads((source_dir / "questions.json").read_text(encoding="utf-8"))
    questions = [q for q in questions if str(q.get("question_id")) not in drop_qids]
    (output_dir / "questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "rule": f"remove questions with train_count < {min_train_count}",
        "min_train_count": min_train_count,
        "removed_question_count": len(drop_qids),
        "removed_question_train_interactions": sum(counts[qid] for qid in drop_qids),
        "split_report": split_report,
    }
    (output_dir / "low_train_count_filter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    graph_dir = output_dir / "graphs"
    if graph_dir.exists():
        shutil.rmtree(graph_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter questions with low train frequency from processed KT data.")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-train-count", type=int, default=5)
    parser.add_argument("--min-seq-len", type=int, default=3)
    args = parser.parse_args()
    filter_low_count_questions(
        Path(args.source_dir),
        Path(args.output_dir),
        args.min_train_count,
        args.min_seq_len,
    )


if __name__ == "__main__":
    main()
