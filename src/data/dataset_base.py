import json
import random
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
        question_multi_concept_idx: Optional[torch.Tensor] = None,
        precompute_history_features: bool = False,
        history_feature_mode: str = "basic",
        precompute_skill_state_features: bool = False,
        source_id: int = 0,
        include_first_interaction: bool = False,
        pad_to_len: Optional[int] = None,
        pad_side: str = "right",
        random_crop: bool = False,
        random_crop_min_len: int = 20,
        random_crop_prob: float = 1.0,
    ):
        self.rows = []
        self.history_features = []
        self.skill_state_features = []
        self.qid_to_idx = qid_to_idx
        self.qid_to_concept_idx = qid_to_concept_idx or {}
        self.max_seq_len = max_seq_len
        self.precompute_history_features = bool(precompute_history_features)
        self.history_feature_mode = str(history_feature_mode)
        self.precompute_skill_state_features = bool(precompute_skill_state_features)
        self.source_id = int(source_id)
        self.include_first_interaction = bool(include_first_interaction)
        self.pad_to_len = int(pad_to_len) if pad_to_len is not None else None
        self.pad_side = str(pad_side)
        self.random_crop = bool(random_crop)
        self.random_crop_min_len = max(int(random_crop_min_len), 1)
        self.random_crop_prob = float(random_crop_prob)
        if self.pad_side not in {"left", "right"}:
            raise ValueError(f"pad_side must be 'left' or 'right', got {self.pad_side}")
        self.question_multi_concept_idx = question_multi_concept_idx.long().cpu() if question_multi_concept_idx is not None else None
        if self.history_feature_mode not in {"basic", "enhanced"}:
            raise ValueError(f"history_feature_mode must be 'basic' or 'enhanced', got {self.history_feature_mode}")
        if (self.precompute_history_features or self.precompute_skill_state_features) and self.question_multi_concept_idx is None:
            raise ValueError("question_multi_concept_idx is required when precomputing history or skill-state features")
        for seq in iter_sequences(path):
            interactions = seq.get("interactions", [])
            mapped = []
            for it in interactions:
                qid = str(it["question_id"])
                if qid in qid_to_idx:
                    mapped.append((qid_to_idx[qid], int(float(it["correct"])), self.qid_to_concept_idx.get(qid, 0)))
                if len(mapped) >= max_seq_len:
                    break
            min_mapped_len = 1 if self.include_first_interaction else 2
            if len(mapped) >= min_mapped_len:
                row = mapped[:max_seq_len]
                self.rows.append(row)
                self.history_features.append(self._precompute_history(row) if self.precompute_history_features else None)
                self.skill_state_features.append(
                    self._precompute_skill_state(row) if self.precompute_skill_state_features else None
                )
        if not self.rows:
            raise ValueError(f"No usable sequences in {path}; check question mapping and min length")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq = self.rows[idx]
        cropped = False
        if self.random_crop:
            seq, cropped = self._random_crop_row(seq)
        input_q, input_correct, input_concepts, target_q, target_correct, target_concepts = self._shift_row(seq)
        input_concept = input_concepts[:, 0] if input_concepts.numel() else torch.zeros(0, dtype=torch.long)
        target_concept = target_concepts[:, 0] if target_concepts.numel() else torch.zeros(0, dtype=torch.long)
        out = {
            "input_q": input_q.long(),
            "input_correct": input_correct.long(),
            "input_concept": input_concept.long(),
            "target_q": target_q.long(),
            "target_concept": target_concept.long(),
            "target_correct": target_correct.float(),
        }
        if self.history_features[idx] is not None:
            out["history_features"] = self._precompute_history(seq) if cropped else self.history_features[idx]
        if self.skill_state_features[idx] is not None:
            out["skill_state_features"] = self._precompute_skill_state(seq) if cropped else self.skill_state_features[idx]
        out["source_id"] = torch.full((target_q.numel(),), self.source_id, dtype=torch.long)
        if self.pad_to_len is not None:
            out["_pad_to_len"] = self.pad_to_len
            out["_pad_side"] = self.pad_side
        return out

    def _random_crop_row(self, row: List[tuple]) -> tuple[List[tuple], bool]:
        n = len(row)
        min_len = max(self.random_crop_min_len, 1 if self.include_first_interaction else 2)
        if n <= min_len or random.random() > self.random_crop_prob:
            return row, False
        crop_len = random.randint(min_len, n)
        start = random.randint(0, n - crop_len)
        return row[start:start + crop_len], True

    def _shift_row(self, row: List[tuple]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q = torch.tensor([x[0] for x in row], dtype=torch.long)
        correct = torch.tensor([x[1] for x in row], dtype=torch.long)
        if self.question_multi_concept_idx is None:
            concepts = torch.tensor([[x[2]] for x in row], dtype=torch.long)
        else:
            concepts = self._concepts_for(q)
        if self.include_first_interaction and len(row) < self.max_seq_len:
            input_q = torch.cat([torch.zeros(1, dtype=torch.long), q[:-1]])
            input_correct = torch.cat([torch.zeros(1, dtype=torch.long), correct[:-1]])
            input_concepts = torch.zeros(q.numel(), concepts.size(1), dtype=torch.long)
            if q.numel() > 1:
                input_concepts[1:] = concepts[:-1]
            return input_q, input_correct, input_concepts, q, correct, concepts
        return q[:-1], correct[:-1], concepts[:-1], q[1:], correct[1:], concepts[1:]

    def _concepts_for(self, q_idx: torch.Tensor) -> torch.Tensor:
        if self.question_multi_concept_idx is None:
            raise ValueError("question_multi_concept_idx is not available")
        if q_idx.numel() == 0:
            return torch.zeros(0, self.question_multi_concept_idx.size(1), dtype=torch.long)
        if int(q_idx.max()) >= self.question_multi_concept_idx.size(0):
            raise ValueError(
                f"Question index out of range while precomputing features: "
                f"max={int(q_idx.max())}, num_questions={self.question_multi_concept_idx.size(0)}"
            )
        return self.question_multi_concept_idx[q_idx]

    @staticmethod
    def _match_target(prev_concepts: torch.Tensor, target_concepts: torch.Tensor) -> torch.Tensor:
        valid = prev_concepts.gt(0).unsqueeze(-1) & target_concepts.gt(0).view(1, 1, -1)
        eq = prev_concepts.unsqueeze(-1).eq(target_concepts.view(1, 1, -1))
        return (eq & valid).any(dim=(-1, -2))

    def _precompute_history(self, row: List[tuple]) -> torch.Tensor:
        _, input_correct, input_concepts, _, _, target_concepts = self._shift_row(row)
        input_correct = input_correct.float()
        seq_len = input_correct.numel()
        denom = torch.log(torch.tensor(float(seq_len + 1), dtype=torch.float32)).clamp_min(1e-6)

        cum_count = torch.arange(1, seq_len + 1, dtype=torch.float32)
        cum_correct = torch.cumsum(input_correct, dim=0)
        overall_acc = cum_correct / cum_count
        overall_seen = torch.log1p(cum_count) / denom
        concept_acc = torch.full((seq_len,), 0.5, dtype=torch.float32)
        concept_seen = torch.zeros(seq_len, dtype=torch.float32)

        enhanced = self.history_feature_mode == "enhanced"
        if enhanced:
            recent3_acc = torch.full((seq_len,), 0.5, dtype=torch.float32)
            recent5_acc = torch.full((seq_len,), 0.5, dtype=torch.float32)
            target_gap = torch.ones(seq_len, dtype=torch.float32)
            target_last_correct = torch.full((seq_len,), 0.5, dtype=torch.float32)
            target_recent_acc = torch.full((seq_len,), 0.5, dtype=torch.float32)

        for t in range(seq_len):
            matched = self._match_target(input_concepts[: t + 1], target_concepts[t])
            count = matched.float().sum()
            if count > 0:
                concept_acc[t] = input_correct[: t + 1][matched].mean()
            concept_seen[t] = torch.log1p(count) / denom

            if not enhanced:
                continue

            recent3_acc[t] = input_correct[max(0, t - 2) : t + 1].mean()
            recent5_acc[t] = input_correct[max(0, t - 4) : t + 1].mean()
            matched_idx = torch.nonzero(matched, as_tuple=False).squeeze(-1)
            if matched_idx.numel() > 0:
                last_idx = int(matched_idx[-1].item())
                target_gap[t] = min(max(float(t - last_idx), 0.0), float(seq_len)) / float(max(seq_len, 1))
                target_last_correct[t] = input_correct[last_idx]
                target_recent_acc[t] = input_correct[matched_idx[-3:]].mean()

        features = [overall_acc, overall_seen, concept_acc, concept_seen]
        if enhanced:
            features.extend([recent3_acc, recent5_acc, target_gap, target_last_correct, target_recent_acc])
        return torch.stack(features, dim=-1)

    def _precompute_skill_state(self, row: List[tuple]) -> torch.Tensor:
        _, input_correct, input_concepts, _, _, target_concepts = self._shift_row(row)
        input_correct = input_correct.float()
        seq_len = input_correct.numel()
        max_concept = int(self.question_multi_concept_idx.max().item()) if self.question_multi_concept_idx is not None else 0
        num_concepts = max(max_concept + 1, 1)
        denom = torch.log(torch.tensor(float(seq_len + 1), dtype=torch.float32)).clamp_min(1e-6)

        counts = torch.zeros(num_concepts, dtype=torch.float32)
        corrects = torch.zeros(num_concepts, dtype=torch.float32)
        last_correct = torch.full((num_concepts,), 0.5, dtype=torch.float32)
        out = torch.zeros(seq_len, 3, dtype=torch.float32)

        for t in range(seq_len):
            for concept in input_concepts[t].tolist():
                concept = int(concept)
                if concept <= 0:
                    continue
                counts[concept] += 1.0
                corrects[concept] += input_correct[t]
                last_correct[concept] = input_correct[t]

            valid_target = target_concepts[t][target_concepts[t].gt(0)]
            if valid_target.numel() == 0:
                out[t, 0] = 0.5
                out[t, 1] = 0.0
                out[t, 2] = 0.5
                continue
            target_count = counts[valid_target]
            target_correct = corrects[valid_target]
            mastery = torch.where(
                target_count > 0,
                target_correct / target_count.clamp_min(1.0),
                torch.full_like(target_count, 0.5),
            )
            seen = torch.log1p(target_count) / denom
            last = torch.where(target_count > 0, last_correct[valid_target], torch.full_like(target_count, 0.5))
            out[t, 0] = mastery.mean()
            out[t, 1] = seen.mean()
            out[t, 2] = last.mean()
        return out
