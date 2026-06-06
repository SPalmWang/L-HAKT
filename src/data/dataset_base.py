import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import Dataset


def read_sequences(path: str | Path) -> List[Dict[str, Any]]:
    return list(iter_sequences(path))


def iter_sequences(path: str | Path) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sequence file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {exc}") from exc


class LHAKTDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        qid_to_idx: Dict[str, int],
        max_seq_len: int,
        qid_to_concept_idx: Optional[Dict[str, int]] = None,
    ):
        self.rows = []
        self.qid_to_idx = qid_to_idx
        self.qid_to_concept_idx = qid_to_concept_idx or {}
        self.max_seq_len = max_seq_len
        for seq in iter_sequences(path):
            interactions = seq.get("interactions", [])
            mapped = []
            for it in interactions:
                qid = str(it["question_id"])
                if qid in qid_to_idx:
                    mapped.append((qid_to_idx[qid], int(float(it["correct"])), self.qid_to_concept_idx.get(qid, 0)))
                if len(mapped) >= max_seq_len:
                    break
            if len(mapped) >= 2:
                self.rows.append(mapped[:max_seq_len])
        if not self.rows:
            raise ValueError(f"No usable sequences in {path}; check question mapping and min length")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq = self.rows[idx]
        input_q = [x[0] for x in seq[:-1]]
        input_correct = [x[1] for x in seq[:-1]]
        input_concept = [x[2] for x in seq[:-1]]
        target_q = [x[0] for x in seq[1:]]
        target_concept = [x[2] for x in seq[1:]]
        target_correct = [x[1] for x in seq[1:]]
        return {
            "input_q": torch.tensor(input_q, dtype=torch.long),
            "input_correct": torch.tensor(input_correct, dtype=torch.long),
            "input_concept": torch.tensor(input_concept, dtype=torch.long),
            "target_q": torch.tensor(target_q, dtype=torch.long),
            "target_concept": torch.tensor(target_concept, dtype=torch.long),
            "target_correct": torch.tensor(target_correct, dtype=torch.float32),
        }
