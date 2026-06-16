import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.collate import kt_collate
from src.data.dataset_base import LHAKTDataset, iter_sequences
from src.data.features import question_concept_features, question_multi_concept_features
from src.evaluate import _auc, build_model_from_checkpoint


def _idx_to_qid(qid_to_idx: Dict[str, int]) -> Dict[int, str]:
    return {idx: qid for qid, idx in qid_to_idx.items()}


def _load_q2c(processed_dir: Path) -> Dict[str, list[str]]:
    path = processed_dir / "q2c.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): [str(x) for x in v] for k, v in data.items()}


def _split_question_stats(processed_dir: Path, split: str) -> Dict[str, Dict[str, float]]:
    total: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for seq in iter_sequences(processed_dir / f"{split}.jsonl"):
        for it in seq.get("interactions", []):
            qid = str(it["question_id"])
            total[qid] += 1
            correct[qid] += int(float(it["correct"]))
    return {
        qid: {
            f"{split}_count": float(count),
            f"{split}_acc": correct[qid] / max(count, 1),
        }
        for qid, count in total.items()
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


@torch.no_grad()
def collect_errors(cfg: Dict[str, Any], checkpoint: str | Path, split: str, output_dir: str | Path, top_k: int) -> None:
    device = torch.device(cfg["training"].get("device", "cpu") if torch.cuda.is_available() else "cpu")
    model, qid_to_idx = build_model_from_checkpoint(cfg, checkpoint, device)
    idx_to_qid = _idx_to_qid(qid_to_idx)
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    concept_to_idx, _, qid_to_concept_idx = question_concept_features(processed_dir, qid_to_idx)
    idx_to_concept = {idx: concept for concept, idx in concept_to_idx.items()}
    question_multi_concept_idx = question_multi_concept_features(processed_dir, qid_to_idx, concept_to_idx)
    q2c = _load_q2c(processed_dir)

    tr = cfg["training"]
    max_seq_len = int(cfg["dataset"].get("max_seq_len", 200))
    use_existing_split_loader = str(cfg["dataset"].get("split_mode", "")).lower() in {
        "existing_train_test",
        "provided_train_test",
    }
    dataset = LHAKTDataset(
        processed_dir / f"{split}.jsonl",
        qid_to_idx,
        max_seq_len,
        qid_to_concept_idx,
        question_multi_concept_idx=question_multi_concept_idx,
        precompute_history_features=bool(tr.get("precompute_history_features", tr.get("use_history_features", False))),
        history_feature_mode=str(tr.get("history_feature_mode", "basic")),
        precompute_skill_state_features=bool(
            tr.get("precompute_skill_state_features", tr.get("use_lightweight_skill_state", False))
        ),
        include_first_interaction=use_existing_split_loader,
        pad_to_len=max_seq_len - 1 if use_existing_split_loader else None,
        pad_side="left" if use_existing_split_loader else "right",
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"].get("batch_size", 128)),
        shuffle=False,
        collate_fn=kt_collate,
    )

    rows_by_q: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "test_count": 0,
        "wrong_count": 0,
        "correct_count": 0,
        "label_sum": 0.0,
        "score_sum": 0.0,
        "abs_error_sum": 0.0,
        "fp_count": 0,
        "fn_count": 0,
        "score_pos_sum": 0.0,
        "score_pos_count": 0,
        "score_neg_sum": 0.0,
        "score_neg_count": 0,
    })
    pred_rows: list[dict[str, Any]] = []
    all_labels = []
    all_scores = []

    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(batch)
        probs = torch.sigmoid(outputs["logits"])
        mask = outputs["mask"].bool()
        q_idx = batch["target_q"][mask].detach().cpu().numpy().astype(int)
        labels = batch["target_correct"][mask].detach().cpu().numpy().astype(int)
        scores = probs[mask].detach().cpu().numpy().astype(float)
        preds = (scores >= 0.5).astype(int)
        all_labels.extend(labels.tolist())
        all_scores.extend(scores.tolist())
        for item_idx, (q_i, label, score, pred) in enumerate(zip(q_idx, labels, scores, preds)):
            qid = idx_to_qid[int(q_i)]
            row = rows_by_q[qid]
            row["test_count"] += 1
            row["wrong_count"] += int(pred != label)
            row["correct_count"] += int(pred == label)
            row["label_sum"] += float(label)
            row["score_sum"] += float(score)
            row["abs_error_sum"] += abs(float(score) - float(label))
            if pred == 1 and label == 0:
                row["fp_count"] += 1
            if pred == 0 and label == 1:
                row["fn_count"] += 1
            if label == 1:
                row["score_pos_sum"] += float(score)
                row["score_pos_count"] += 1
            else:
                row["score_neg_sum"] += float(score)
                row["score_neg_count"] += 1
            pred_rows.append({
                "batch_idx": batch_idx,
                "item_idx": item_idx,
                "question_id": qid,
                "label": int(label),
                "score": float(score),
                "pred": int(pred),
                "wrong": int(pred != label),
                "concept_ids": "|".join(q2c.get(qid, [])),
            })

    train_stats = _split_question_stats(processed_dir, "train")
    split_stats = _split_question_stats(processed_dir, split)
    summary_rows = []
    for qid, row in rows_by_q.items():
        test_count = int(row["test_count"])
        wrong_count = int(row["wrong_count"])
        label_mean = row["label_sum"] / max(test_count, 1)
        score_mean = row["score_sum"] / max(test_count, 1)
        concepts = q2c.get(qid, [])
        first_concept_idx = qid_to_concept_idx.get(qid, 0)
        first_concept = idx_to_concept.get(first_concept_idx, "")
        train_count = train_stats.get(qid, {}).get("train_count", 0.0)
        train_acc = train_stats.get(qid, {}).get("train_acc", 0.5)
        summary_rows.append({
            "question_id": qid,
            "wrong_count": wrong_count,
            "test_count": test_count,
            "error_rate": wrong_count / max(test_count, 1),
            "test_acc": split_stats.get(qid, {}).get(f"{split}_acc", label_mean),
            "pred_mean": score_mean,
            "mean_abs_error": row["abs_error_sum"] / max(test_count, 1),
            "fp_count": int(row["fp_count"]),
            "fn_count": int(row["fn_count"]),
            "pos_count": int(row["score_pos_count"]),
            "neg_count": int(row["score_neg_count"]),
            "pos_pred_mean": row["score_pos_sum"] / max(row["score_pos_count"], 1),
            "neg_pred_mean": row["score_neg_sum"] / max(row["score_neg_count"], 1),
            "train_count": int(train_count),
            "train_acc": train_acc,
            "train_test_acc_gap": label_mean - train_acc,
            "concept_ids": "|".join(concepts),
            "first_concept": first_concept,
        })
    summary_rows.sort(key=lambda r: (r["wrong_count"], r["error_rate"], r["test_count"]), reverse=True)

    labels_np = np.asarray(all_labels, dtype=np.int64)
    scores_np = np.asarray(all_scores, dtype=np.float64)
    metrics = {
        "split": split,
        "num_interactions": int(labels_np.size),
        "acc": float(np.mean((scores_np >= 0.5).astype(np.int64) == labels_np)) if labels_np.size else 0.0,
        "auc": _auc(labels_np, scores_np) if labels_np.size else 0.5,
        "num_questions": len(summary_rows),
        "checkpoint": str(checkpoint),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_dir / f"{split}_question_errors.csv",
        summary_rows,
        [
            "question_id", "wrong_count", "test_count", "error_rate", "test_acc", "pred_mean",
            "mean_abs_error", "fp_count", "fn_count", "pos_count", "neg_count", "pos_pred_mean",
            "neg_pred_mean", "train_count", "train_acc", "train_test_acc_gap", "concept_ids", "first_concept",
        ],
    )
    _write_csv(
        out_dir / f"{split}_predictions.csv",
        pred_rows,
        ["batch_idx", "item_idx", "question_id", "label", "score", "pred", "wrong", "concept_ids"],
    )
    (out_dir / f"{split}_error_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({**metrics, "top_questions": summary_rows[:top_k]}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect question-level prediction errors.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()
    cfg = load_config(args.config)
    output_dir = args.output_dir or str(Path(cfg.get("output", {}).get("dir", "outputs")) / "analysis")
    collect_errors(cfg, args.checkpoint, args.split, output_dir, args.top_k)


if __name__ == "__main__":
    main()
