import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import torch

from src.data.dataset_base import iter_sequences


def question_concept_features(processed_dir: str | Path, qid_to_idx: Dict[str, int]) -> Tuple[Dict[str, int], torch.Tensor, Dict[str, int]]:
    processed_dir = Path(processed_dir)
    q2c_path = processed_dir / "q2c.json"
    q2c = json.loads(q2c_path.read_text(encoding="utf-8")) if q2c_path.exists() else {}
    concept_vocab = sorted({str(c) for vals in q2c.values() for c in vals}, key=str)
    concept_to_idx = {concept: idx + 1 for idx, concept in enumerate(concept_vocab)}
    q_concept = torch.zeros(len(qid_to_idx), dtype=torch.long)
    qid_to_concept_idx: Dict[str, int] = {}
    for qid, q_idx in qid_to_idx.items():
        concepts = [str(c) for c in q2c.get(str(qid), [])]
        if concepts:
            c_idx = concept_to_idx.get(concepts[0], 0)
            q_concept[q_idx] = c_idx
            qid_to_concept_idx[str(qid)] = c_idx
    return concept_to_idx, q_concept, qid_to_concept_idx


def question_multi_concept_features(
    processed_dir: str | Path,
    qid_to_idx: Dict[str, int],
    concept_to_idx: Dict[str, int],
) -> torch.Tensor:
    processed_dir = Path(processed_dir)
    q2c_path = processed_dir / "q2c.json"
    q2c = json.loads(q2c_path.read_text(encoding="utf-8")) if q2c_path.exists() else {}
    max_concepts = max((len(vals) for vals in q2c.values()), default=1)
    max_concepts = max(1, int(max_concepts))
    out = torch.zeros(len(qid_to_idx), max_concepts, dtype=torch.long)
    for qid, q_idx in qid_to_idx.items():
        vals = [concept_to_idx[str(c)] for c in q2c.get(str(qid), []) if str(c) in concept_to_idx]
        if vals:
            out[q_idx, : min(len(vals), max_concepts)] = torch.tensor(vals[:max_concepts], dtype=torch.long)
    return out


def train_question_stats(processed_dir: str | Path, qid_to_idx: Dict[str, int]) -> torch.Tensor:
    processed_dir = Path(processed_dir)
    correct: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for seq in iter_sequences(processed_dir / "train.jsonl"):
        for it in seq.get("interactions", []):
            qid = str(it["question_id"])
            if qid not in qid_to_idx:
                continue
            total[qid] += 1
            correct[qid] += int(float(it["correct"]))
    if total:
        global_acc = sum(correct.values()) / max(sum(total.values()), 1)
        max_count = max(total.values())
    else:
        global_acc = 0.5
        max_count = 1
    stats = torch.zeros(len(qid_to_idx), 2, dtype=torch.float32)
    for qid, q_idx in qid_to_idx.items():
        count = total[qid]
        acc = correct[qid] / count if count else global_acc
        freq = math.log1p(count) / math.log1p(max_count)
        stats[q_idx, 0] = float(acc)
        stats[q_idx, 1] = float(freq)
    return stats


def train_concept_stats(
    processed_dir: str | Path,
    qid_to_concept_idx: Dict[str, int],
    num_concepts: int,
) -> torch.Tensor:
    processed_dir = Path(processed_dir)
    correct: Counter[int] = Counter()
    total: Counter[int] = Counter()
    for seq in iter_sequences(processed_dir / "train.jsonl"):
        for it in seq.get("interactions", []):
            c_idx = qid_to_concept_idx.get(str(it["question_id"]), 0)
            if c_idx <= 0:
                continue
            total[c_idx] += 1
            correct[c_idx] += int(float(it["correct"]))
    if total:
        global_acc = sum(correct.values()) / max(sum(total.values()), 1)
        max_count = max(total.values())
    else:
        global_acc = 0.5
        max_count = 1
    stats = torch.zeros(num_concepts + 1, 2, dtype=torch.float32)
    stats[:, 0] = float(global_acc)
    for c_idx in range(1, num_concepts + 1):
        count = total[c_idx]
        acc = correct[c_idx] / count if count else global_acc
        freq = math.log1p(count) / math.log1p(max_count)
        stats[c_idx, 0] = float(acc)
        stats[c_idx, 1] = float(freq)
    return stats


def question_level_features(processed_dir: str | Path, qid_to_idx: Dict[str, int]) -> torch.Tensor:
    processed_dir = Path(processed_dir)
    teacher_path = processed_dir / "teacher" / "teacher_artifacts.json"
    levels = torch.ones(len(qid_to_idx), dtype=torch.long)
    if not teacher_path.exists():
        return levels
    teacher = json.loads(teacher_path.read_text(encoding="utf-8"))
    concept_levels = {
        str(c): int(meta.get("level", 1))
        for c, meta in teacher.get("concepts", {}).items()
    }
    for qid, q_idx in qid_to_idx.items():
        meta = teacher.get("questions", {}).get(str(qid), {})
        concepts = [str(c) for c in meta.get("knowledge_points", [])]
        vals = [concept_levels.get(c, 1) for c in concepts]
        if vals:
            levels[q_idx] = max(1, min(4, int(round(sum(vals) / len(vals)))))
    return levels
