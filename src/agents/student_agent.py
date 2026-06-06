import json
import csv
import random
import bisect
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import ensure_dir, load_config, parse_config_arg, set_seed


class QuestionBank:
    def __init__(self) -> None:
        self.questions: List[Dict[str, Any]] = []
        self.knowledge_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    @classmethod
    def from_teacher_artifacts(cls, path: str | Path) -> "QuestionBank":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Teacher artifacts not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        qb = cls()
        for qid, meta in data.get("questions", {}).items():
            kps = meta.get("knowledge_points") or meta.get("concept_ids") or []
            if not kps:
                continue
            question = {
                "qid": str(qid),
                "knowledge_points": [str(k) for k in kps],
                "difficulty": float(meta.get("difficulty", 3.0)),
                "question_text": meta.get("question_text", ""),
            }
            qb.questions.append(question)
            for kp in question["knowledge_points"]:
                qb.knowledge_map[kp].append(question)
        if not qb.questions:
            raise ValueError(f"No usable questions in teacher artifacts: {path}")
        return qb

    def attach_skill_iids(self, csv_path: str | Path) -> None:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            return
        q2skills: Dict[str, List[str]] = defaultdict(list)
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                q2skills[str(row["question_id"])].append(str(row["skill_iid"]))
        for question in self.questions:
            question["skill_iids"] = sorted(set(q2skills.get(question["qid"], [])), key=str)


class StudentSimulator:
    def __init__(self, knowledge_graph: Dict[str, Any], rng: random.Random, target_accuracy: float = 0.65):
        nodes = knowledge_graph.get("nodes", [])
        if not nodes:
            raise ValueError("Knowledge graph has no concept nodes for simulation")
        self.rng = rng
        self.edges = defaultdict(list)
        for edge in knowledge_graph.get("edges", []):
            self.edges[str(edge["source"])].append(str(edge["target"]))
        self.levels = {str(k): int(v) for k, v in knowledge_graph.get("levels", {}).items()}
        self.knowledge_state = {str(kp): rng.betavariate(2, 2) for kp in nodes}
        self.careless_rate = rng.betavariate(1, 5)
        self.memory_decay = rng.uniform(0.8, 0.95)
        self.target_accuracy = float(np.clip(target_accuracy, 0.05, 0.95))

    def generate_sequence(self, question_bank: QuestionBank, max_length: int) -> List[Dict[str, Any]]:
        sequence = []
        current_kps: List[str] = []
        for t in range(max_length):
            question = self._select_question(question_bank, current_kps)
            correct = self._simulate_answer(question)
            sequence.append({
                "question_id": question["qid"],
                "concept_ids": question["knowledge_points"],
                "skill_iids": question.get("skill_iids", []),
                "correct": int(correct),
                "timestamp": t,
                "difficulty": question["difficulty"],
                "source": "synthetic",
            })
            self._update_knowledge_state(question, correct)
            current_kps = self._update_knowledge_path(question, correct)
        return sequence

    def _select_question(self, qb: QuestionBank, current_kps: List[str]) -> Dict[str, Any]:
        if current_kps and self.rng.random() < 0.7:
            related = self.edges.get(current_kps[-1], [])
            candidates = [kp for kp in related if kp in qb.knowledge_map]
            if candidates:
                selected_kp = self.rng.choice(candidates)
                return self.rng.choice(qb.knowledge_map[selected_kp])
        chooser = getattr(qb, "weighted_choice", None)
        return chooser() if chooser else self.rng.choice(qb.questions)

    def _simulate_answer(self, question: Dict[str, Any]) -> bool:
        kps = question["knowledge_points"]
        mastery = float(np.mean([self.knowledge_state.get(kp, 0.5) for kp in kps]))
        avg_level = float(np.mean([self.levels.get(kp, 1) for kp in kps])) if kps else 1.0
        difficulty_factor = 1.0 - (0.55 * float(question["difficulty"]) + 0.45 * avg_level) / 12.0
        base_prob = mastery * max(0.2, difficulty_factor)
        final_prob = self.target_accuracy + self.rng.gauss(0, 0.01)
        return self.rng.random() < max(0.01, min(0.99, final_prob))

    def _update_knowledge_state(self, question: Dict[str, Any], correct: bool) -> None:
        avg_level = float(np.mean([self.levels.get(kp, 1) for kp in question["knowledge_points"]])) if question["knowledge_points"] else 1.0
        delta = (0.14 / avg_level) if correct else (-0.06 * avg_level)
        for kp in question["knowledge_points"]:
            old = self.knowledge_state.get(kp, 0.5)
            level_decay = self.memory_decay ** self.levels.get(kp, 1)
            new = old * level_decay + delta * (1.0 - level_decay)
            self.knowledge_state[kp] = float(np.clip(new, 0.0, 1.0))

    def _update_knowledge_path(self, question: Dict[str, Any], correct: bool) -> List[str]:
        kps = question["knowledge_points"]
        return kps[-1:] if correct else kps[:1]


def _knowledge_graph_from_teacher(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    nodes = set(data.get("concepts", {}).keys())
    levels = {str(c): int(meta.get("level", 1)) for c, meta in data.get("concepts", {}).items()}
    edges = []
    for edge in data.get("concept_edges", []):
        src, tgt = str(edge["source"]), str(edge["target"])
        nodes.add(src)
        nodes.add(tgt)
        edges.append({"source": src, "target": tgt, "type": edge.get("type", "related")})
    for meta in data.get("questions", {}).values():
        kps = [str(x) for x in meta.get("knowledge_points", [])]
        nodes.update(kps)
        for rel in meta.get("hierarchy", []) + meta.get("dependencies", []):
            src = str(rel.get("parent") or rel.get("source") or "")
            tgt = str(rel.get("child") or rel.get("target") or "")
            if src and tgt:
                nodes.update([src, tgt])
                edges.append({"source": src, "target": tgt, "type": "llm_dependency"})
    return {"nodes": sorted(nodes), "edges": edges, "levels": levels}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _real_behavior_profiles(processed_dir: Path) -> Tuple[List[Tuple[int, float]], Counter[str]]:
    seqs = _read_jsonl(processed_dir / "train.jsonl")
    profiles: List[Tuple[int, float]] = []
    q_counts: Counter[str] = Counter()
    for seq in seqs:
        interactions = seq.get("interactions", [])
        if len(interactions) < 2:
            continue
        correct = [int(it["correct"]) for it in interactions]
        profiles.append((len(interactions), float(np.mean(correct))))
        q_counts.update(str(it["question_id"]) for it in interactions)
    if not profiles:
        profiles = [(50, 0.65)]
    return profiles, q_counts


def _weighted_question_patch(qb: QuestionBank, q_counts: Counter[str], rng: random.Random) -> None:
    weights = [max(1, q_counts.get(q["qid"], 0)) for q in qb.questions]
    cumulative: List[int] = []
    total = 0
    for weight in weights:
        total += int(weight)
        cumulative.append(total)
    if total <= 0:
        raise ValueError("Weighted question sampler has non-positive total weight")

    def weighted_choice() -> Dict[str, Any]:
        idx = bisect.bisect_left(cumulative, rng.randint(1, total))
        return qb.questions[min(idx, len(qb.questions) - 1)]

    qb.weighted_choice = weighted_choice  # type: ignore[attr-defined]


def _write_synthetic_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "student_id", "order_id", "timestamp", "question_id", "correct",
                "concept_ids_json", "skill_iids_json", "difficulty", "source",
                "target_accuracy", "careless_rate", "memory_decay",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def generate_synthetic(cfg: Dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    training = cfg.get("training", {})
    student_cfg = cfg.get("student_agent", {})
    processed_dir = Path(dataset["processed_dir"])
    teacher_path = processed_dir / "teacher" / "teacher_artifacts.json"
    qb = QuestionBank.from_teacher_artifacts(teacher_path)
    qb.attach_skill_iids(processed_dir / "teacher" / "teacher_question_skill_hierarchy.csv")
    kg = _knowledge_graph_from_teacher(teacher_path)
    seed = int(training.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)
    profiles, q_counts = _real_behavior_profiles(processed_dir)
    _weighted_question_patch(qb, q_counts, rng)
    num_students = int(student_cfg.get("num_students", len(profiles)))
    max_len = int(student_cfg.get("max_sequence_length", dataset.get("max_seq_len", 200)))
    out_dir = ensure_dir(processed_dir / "synthetic")
    out_path = out_dir / "synthetic_sequences.jsonl"
    csv_path = out_dir / "synthetic_interactions.csv"
    with out_path.open("w", encoding="utf-8") as f, csv_path.open("w", encoding="utf-8", newline="") as csv_f:
        csv_writer = csv.DictWriter(
            csv_f,
            fieldnames=[
                "student_id", "order_id", "timestamp", "question_id", "correct",
                "concept_ids_json", "skill_iids_json", "difficulty", "source",
                "target_accuracy", "careless_rate", "memory_decay",
            ],
        )
        csv_writer.writeheader()
        for sid in range(num_students):
            sampled_len, target_accuracy = rng.choice(profiles)
            simulator = StudentSimulator(kg, rng, target_accuracy=target_accuracy)
            seq_len = max(2, min(max_len, sampled_len))
            seq = simulator.generate_sequence(qb, seq_len)
            for it in seq:
                it["student_id"] = f"synthetic_{sid}"
            for order_id, it in enumerate(seq):
                csv_writer.writerow({
                    "student_id": f"synthetic_{sid}",
                    "order_id": order_id,
                    "timestamp": it["timestamp"],
                    "question_id": it["question_id"],
                    "correct": it["correct"],
                    "concept_ids_json": json.dumps(it.get("concept_ids", []), ensure_ascii=False),
                    "skill_iids_json": json.dumps(it.get("skill_iids", []), ensure_ascii=False),
                    "difficulty": it.get("difficulty", ""),
                    "source": "synthetic",
                    "target_accuracy": target_accuracy,
                    "careless_rate": simulator.careless_rate,
                    "memory_decay": simulator.memory_decay,
                })
            row = {
                "student_id": f"synthetic_{sid}",
                "interactions": seq,
                "final_knowledge": simulator.knowledge_state,
                "source": "synthetic",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_config_arg("Run L-HAKT Student Agent")
    generate_synthetic(load_config(args.config))


if __name__ == "__main__":
    main()
