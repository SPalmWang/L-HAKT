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
        self.question_by_id: Dict[str, Dict[str, Any]] = {}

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
            qb.question_by_id[question["qid"]] = question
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
    def __init__(
        self,
        knowledge_graph: Dict[str, Any],
        rng: random.Random,
        target_accuracy: float = 0.65,
        behavior_style: Optional[Dict[str, Any]] = None,
    ):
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
        self.behavior_style = behavior_style or {}
        self.global_accuracy = float(self.behavior_style.get("global_accuracy", self.target_accuracy))
        self.q_accuracy: Dict[str, float] = {
            str(k): float(v) for k, v in self.behavior_style.get("question_accuracy", {}).items()
        }
        self.c_accuracy: Dict[str, float] = {
            str(k): float(v) for k, v in self.behavior_style.get("concept_accuracy", {}).items()
        }
        self.q_transitions: Dict[str, List[Tuple[str, int]]] = {
            str(k): [(str(qid), int(w)) for qid, w in values]
            for k, values in self.behavior_style.get("question_transitions", {}).items()
        }
        self.transition_prob = float(self.behavior_style.get("transition_prob", 0.65))
        self.style_strength = float(self.behavior_style.get("style_strength", 0.75))
        self.focus_concepts: List[str] = [str(x) for x in self.behavior_style.get("focus_concepts", [])]
        self.focus_concept_prob = float(self.behavior_style.get("focus_concept_prob", 0.0))
        self.transition_dropout = float(self.behavior_style.get("transition_dropout", 0.0))
        self.accuracy_calibration_strength = float(self.behavior_style.get("accuracy_calibration_strength", 0.0))

    def generate_sequence(self, question_bank: QuestionBank, max_length: int) -> List[Dict[str, Any]]:
        sequence = []
        current_kps: List[str] = []
        if self.focus_concepts and self.rng.random() < self.focus_concept_prob:
            current_kps = [self.rng.choice(self.focus_concepts)]
        previous_qid = ""
        for t in range(max_length):
            question = self._select_question(question_bank, current_kps, previous_qid)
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
            previous_qid = question["qid"]
        if self.accuracy_calibration_strength > 0.0:
            self._calibrate_sequence_accuracy(sequence)
        return sequence

    def _select_question(self, qb: QuestionBank, current_kps: List[str], previous_qid: str = "") -> Dict[str, Any]:
        if previous_qid and self.rng.random() < self.transition_prob and self.rng.random() >= self.transition_dropout:
            transitions = self.q_transitions.get(previous_qid, [])
            if transitions:
                total = sum(weight for _, weight in transitions)
                if total > 0:
                    pick = self.rng.randint(1, total)
                    acc = 0
                    for qid, weight in transitions:
                        acc += weight
                        if acc >= pick and qid in qb.question_by_id:
                            return qb.question_by_id[qid]
        if current_kps and self.rng.random() < 0.7:
            related = self.edges.get(current_kps[-1], [])
            candidates = [kp for kp in related if kp in qb.knowledge_map]
            if candidates:
                selected_kp = self.rng.choice(candidates)
                chooser = getattr(qb, "weighted_choice_for_concept", None)
                return chooser(selected_kp) if chooser else self.rng.choice(qb.knowledge_map[selected_kp])
        chooser = getattr(qb, "weighted_choice", None)
        return chooser() if chooser else self.rng.choice(qb.questions)

    def _simulate_answer(self, question: Dict[str, Any]) -> bool:
        kps = question["knowledge_points"]
        mastery = float(np.mean([self.knowledge_state.get(kp, 0.5) for kp in kps]))
        avg_level = float(np.mean([self.levels.get(kp, 1) for kp in kps])) if kps else 1.0
        difficulty_factor = 1.0 - (0.55 * float(question["difficulty"]) + 0.45 * avg_level) / 12.0
        base_prob = mastery * max(0.2, difficulty_factor)
        qid = str(question["qid"])
        q_acc = self.q_accuracy.get(qid)
        if q_acc is None and kps:
            c_vals = [self.c_accuracy[kp] for kp in kps if kp in self.c_accuracy]
            q_acc = float(np.mean(c_vals)) if c_vals else self.global_accuracy
        elif q_acc is None:
            q_acc = self.global_accuracy
        ability_offset = self.target_accuracy - self.global_accuracy
        style_prob = float(q_acc) + ability_offset
        final_prob = (1.0 - self.style_strength) * base_prob + self.style_strength * style_prob
        final_prob += self.rng.gauss(0, 0.02)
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

    def _calibrate_sequence_accuracy(self, sequence: List[Dict[str, Any]]) -> None:
        if not sequence:
            return
        current_correct = sum(int(it["correct"]) for it in sequence)
        target_correct = int(round(self.target_accuracy * len(sequence)))
        delta = target_correct - current_correct
        max_flips = int(round(abs(delta) * max(0.0, min(1.0, self.accuracy_calibration_strength))))
        if max_flips <= 0:
            return

        def expected_accuracy(row: Dict[str, Any]) -> float:
            qid = str(row["question_id"])
            if qid in self.q_accuracy:
                return self.q_accuracy[qid]
            vals = [self.c_accuracy[str(c)] for c in row.get("concept_ids", []) if str(c) in self.c_accuracy]
            return float(np.mean(vals)) if vals else self.global_accuracy

        if delta > 0:
            candidates = [idx for idx, it in enumerate(sequence) if int(it["correct"]) == 0]
            candidates.sort(key=lambda idx: expected_accuracy(sequence[idx]), reverse=True)
            for idx in candidates[:max_flips]:
                sequence[idx]["correct"] = 1
        else:
            candidates = [idx for idx, it in enumerate(sequence) if int(it["correct"]) == 1]
            candidates.sort(key=lambda idx: expected_accuracy(sequence[idx]))
            for idx in candidates[:max_flips]:
                sequence[idx]["correct"] = 0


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


def _real_behavior_profiles(processed_dir: Path) -> Tuple[List[Tuple[int, float]], Counter[str], Dict[str, Any]]:
    seqs = _read_jsonl(processed_dir / "train.jsonl")
    profiles: List[Tuple[int, float]] = []
    q_counts: Counter[str] = Counter()
    q_correct: Counter[str] = Counter()
    c_counts: Counter[str] = Counter()
    c_correct: Counter[str] = Counter()
    transitions: Counter[Tuple[str, str]] = Counter()
    total_correct = 0
    total_seen = 0
    for seq in seqs:
        interactions = seq.get("interactions", [])
        if len(interactions) < 2:
            continue
        correct = [int(it["correct"]) for it in interactions]
        profiles.append((len(interactions), float(np.mean(correct))))
        prev_qid = ""
        for it in interactions:
            qid = str(it["question_id"])
            y = int(it["correct"])
            q_counts[qid] += 1
            q_correct[qid] += y
            total_correct += y
            total_seen += 1
            for c in it.get("concept_ids", []):
                c = str(c)
                c_counts[c] += 1
                c_correct[c] += y
            if prev_qid and prev_qid != qid:
                transitions[(prev_qid, qid)] += 1
            prev_qid = qid
    if not profiles:
        profiles = [(50, 0.65)]
    global_acc = total_correct / max(total_seen, 1)
    q_acc = {
        qid: (q_correct[qid] + 5.0 * global_acc) / (q_counts[qid] + 5.0)
        for qid in q_counts
    }
    c_acc = {
        cid: (c_correct[cid] + 5.0 * global_acc) / (c_counts[cid] + 5.0)
        for cid in c_counts
    }
    by_prev: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    max_edges_per_question = 20
    tmp: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for (src, tgt), weight in transitions.items():
        tmp[src].append((tgt, int(weight)))
    for src, values in tmp.items():
        by_prev[src] = sorted(values, key=lambda x: x[1], reverse=True)[:max_edges_per_question]
    behavior_style = {
        "global_accuracy": global_acc,
        "question_accuracy": q_acc,
        "concept_accuracy": c_acc,
        "question_counts": dict(q_counts),
        "concept_counts": dict(c_counts),
        "question_transitions": dict(by_prev),
    }
    return profiles, q_counts, behavior_style


def _weighted_question_patch(
    qb: QuestionBank,
    q_counts: Counter[str],
    behavior_style: Dict[str, Any],
    sampler_cfg: Dict[str, Any],
    rng: random.Random,
) -> Dict[str, Any]:
    mode = str(sampler_cfg.get("mode", "frequency")).lower()
    smoothing = float(sampler_cfg.get("smoothing", 5.0))
    freq_power = float(sampler_cfg.get("frequency_power", 1.0 if mode == "frequency" else 0.25))
    tail_boost = float(sampler_cfg.get("tail_boost", 0.0 if mode == "frequency" else 1.0))
    concept_tail_boost = float(sampler_cfg.get("concept_tail_boost", 0.0))
    weak_accuracy_boost = float(sampler_cfg.get("weak_accuracy_boost", 0.0))
    min_weight = float(sampler_cfg.get("min_weight", 1e-3))
    max_weight = float(sampler_cfg.get("max_weight", 100.0))

    if mode not in {"frequency", "balanced", "long_tail", "hybrid"}:
        raise ValueError(f"student_agent.sampler.mode must be frequency/balanced/long_tail/hybrid, got {mode}")

    q_acc = {str(k): float(v) for k, v in behavior_style.get("question_accuracy", {}).items()}
    c_acc = {str(k): float(v) for k, v in behavior_style.get("concept_accuracy", {}).items()}
    c_counts = Counter({str(k): int(v) for k, v in behavior_style.get("concept_counts", {}).items()})
    global_acc = float(behavior_style.get("global_accuracy", 0.65))

    positive_q_counts = [int(v) for v in q_counts.values() if int(v) > 0]
    median_q = float(np.median(positive_q_counts)) if positive_q_counts else 1.0
    tail_reference = float(sampler_cfg.get("tail_reference_count", max(1.0, median_q)))
    positive_c_counts = [int(v) for v in c_counts.values() if int(v) > 0]
    median_c = float(np.median(positive_c_counts)) if positive_c_counts else 1.0

    def question_weight(question: Dict[str, Any]) -> float:
        qid = str(question["qid"])
        count = float(q_counts.get(qid, 0))
        if mode == "frequency":
            weight = max(1.0, count)
        elif mode == "balanced":
            weight = 1.0
        else:
            freq = (count + smoothing) ** freq_power
            tail = ((tail_reference + smoothing) / (count + smoothing)) ** tail_boost
            weight = freq * tail
        if concept_tail_boost > 0.0:
            concept_weights = []
            for concept in question.get("knowledge_points", []):
                c_count = float(c_counts.get(str(concept), 0))
                concept_weights.append(((median_c + smoothing) / (c_count + smoothing)) ** concept_tail_boost)
            if concept_weights:
                weight *= float(np.mean(concept_weights))
        if weak_accuracy_boost > 0.0:
            q_accuracy = q_acc.get(qid)
            if q_accuracy is None:
                vals = [c_acc[str(c)] for c in question.get("knowledge_points", []) if str(c) in c_acc]
                q_accuracy = float(np.mean(vals)) if vals else global_acc
            weight *= 1.0 + weak_accuracy_boost * max(0.0, 1.0 - float(q_accuracy))
        return float(np.clip(weight, min_weight, max_weight))

    raw_weights = [question_weight(q) for q in qb.questions]
    total_raw = float(sum(raw_weights))
    if total_raw <= 0.0:
        raise ValueError("Weighted question sampler has non-positive total weight")
    scale = 1_000_000.0 / total_raw
    int_weights = [max(1, int(round(w * scale))) for w in raw_weights]

    def build_cumulative(items: List[Dict[str, Any]], weights: List[int]) -> Tuple[List[int], int]:
        cumulative: List[int] = []
        total = 0
        for weight in weights:
            total += int(weight)
            cumulative.append(total)
        if total <= 0:
            raise ValueError("Weighted sampler has non-positive total")
        return cumulative, total

    cumulative, total = build_cumulative(qb.questions, int_weights)

    def weighted_choice() -> Dict[str, Any]:
        idx = bisect.bisect_left(cumulative, rng.randint(1, total))
        return qb.questions[min(idx, len(qb.questions) - 1)]

    qb.weighted_choice = weighted_choice  # type: ignore[attr-defined]
    by_concept: Dict[str, Tuple[List[Dict[str, Any]], List[int], List[int], int]] = {}
    qid_to_weight = {q["qid"]: w for q, w in zip(qb.questions, int_weights)}
    for concept, questions in qb.knowledge_map.items():
        weights = [qid_to_weight[q["qid"]] for q in questions]
        c_cumulative, c_total = build_cumulative(questions, weights)
        by_concept[str(concept)] = (questions, weights, c_cumulative, c_total)

    def weighted_choice_for_concept(concept: str) -> Dict[str, Any]:
        row = by_concept.get(str(concept))
        if row is None:
            return weighted_choice()
        questions, _, c_cumulative, c_total = row
        idx = bisect.bisect_left(c_cumulative, rng.randint(1, c_total))
        return questions[min(idx, len(questions) - 1)]

    qb.weighted_choice_for_concept = weighted_choice_for_concept  # type: ignore[attr-defined]
    return {
        "mode": mode,
        "num_questions": len(qb.questions),
        "median_question_count": median_q,
        "median_concept_count": median_c,
        "min_sampler_weight": float(min(raw_weights)),
        "max_sampler_weight": float(max(raw_weights)),
        "mean_sampler_weight": float(np.mean(raw_weights)),
    }


def _focus_concepts(behavior_style: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    limit = int(cfg.get("limit", 0))
    if limit <= 0:
        return []
    c_counts = Counter({str(k): int(v) for k, v in behavior_style.get("concept_counts", {}).items()})
    c_acc = {str(k): float(v) for k, v in behavior_style.get("concept_accuracy", {}).items()}
    if not c_counts:
        return []
    max_count_log = float(np.log1p(max(c_counts.values()))) if c_counts else 1.0
    rarity_weight = float(cfg.get("rarity_weight", 0.5))
    weakness_weight = float(cfg.get("weakness_weight", 0.5))
    rows = []
    for concept, count in c_counts.items():
        rarity = 1.0 - (float(np.log1p(count)) / max(max_count_log, 1e-8))
        weakness = 1.0 - c_acc.get(concept, float(behavior_style.get("global_accuracy", 0.65)))
        score = rarity_weight * rarity + weakness_weight * weakness
        rows.append((score, concept))
    return [concept for _, concept in sorted(rows, reverse=True)[:limit]]


def _sequence_quality(
    seq: List[Dict[str, Any]],
    target_accuracy: float,
    behavior_style: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[bool, Dict[str, float]]:
    if not seq:
        return False, {"empty": 1.0}
    q_counts = behavior_style.get("_qc_question_counts")
    if q_counts is None:
        q_counts = Counter({str(k): int(v) for k, v in behavior_style.get("question_counts", {}).items()})
    q_transitions = behavior_style.get("_qc_transition_sets")
    if q_transitions is None:
        q_transitions = {
            str(k): {str(qid) for qid, _ in values}
            for k, values in behavior_style.get("question_transitions", {}).items()
        }
    rare_threshold = int(cfg.get("rare_question_threshold", 5))
    max_rare_fraction = float(cfg.get("max_rare_question_fraction", 1.0))
    min_known_transition_fraction = float(cfg.get("min_known_transition_fraction", 0.0))
    max_repeat_question_fraction = float(cfg.get("max_repeat_question_fraction", 1.0))
    accuracy_tolerance = float(cfg.get("accuracy_tolerance", 1.0))

    qids = [str(it["question_id"]) for it in seq]
    labels = [int(it["correct"]) for it in seq]
    rare_fraction = sum(1 for qid in qids if q_counts.get(qid, 0) < rare_threshold) / max(len(qids), 1)
    repeat_fraction = 1.0 - (len(set(qids)) / max(len(qids), 1))
    if len(qids) > 1:
        known = 0
        for prev, cur in zip(qids[:-1], qids[1:]):
            if cur in q_transitions.get(prev, set()):
                known += 1
        known_transition_fraction = known / max(len(qids) - 1, 1)
    else:
        known_transition_fraction = 1.0
    accuracy = sum(labels) / max(len(labels), 1)
    accuracy_gap = abs(accuracy - float(target_accuracy))
    metrics = {
        "accuracy": accuracy,
        "accuracy_gap": accuracy_gap,
        "rare_question_fraction": rare_fraction,
        "known_transition_fraction": known_transition_fraction,
        "repeat_question_fraction": repeat_fraction,
    }
    ok = (
        rare_fraction <= max_rare_fraction
        and known_transition_fraction >= min_known_transition_fraction
        and repeat_fraction <= max_repeat_question_fraction
        and accuracy_gap <= accuracy_tolerance
    )
    return ok, metrics


def _replacement_question(
    qb: QuestionBank,
    concepts: List[str],
    q_counts: Counter[str],
    rare_threshold: int,
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for concept in concepts:
        candidates.extend(qb.knowledge_map.get(str(concept), []))
    if not candidates:
        return None
    reliable = [q for q in candidates if q_counts.get(str(q["qid"]), 0) >= rare_threshold]
    pool = reliable or candidates
    weights = [max(1, q_counts.get(str(q["qid"]), 0)) for q in pool]
    total = sum(weights)
    pick = rng.randint(1, total)
    acc = 0
    for question, weight in zip(pool, weights):
        acc += weight
        if acc >= pick:
            return question
    return pool[-1]


def _repair_sequence_quality(
    seq: List[Dict[str, Any]],
    qb: QuestionBank,
    simulator: StudentSimulator,
    behavior_style: Dict[str, Any],
    cfg: Dict[str, Any],
    rng: random.Random,
) -> Dict[str, float]:
    q_counts = behavior_style.get("_qc_question_counts")
    if q_counts is None:
        q_counts = Counter({str(k): int(v) for k, v in behavior_style.get("question_counts", {}).items()})
    rare_threshold = int(cfg.get("rare_question_threshold", 5))
    max_rare_fraction = float(cfg.get("max_rare_question_fraction", 1.0))
    repair_fraction = max(0.0, min(1.0, float(cfg.get("repair_fraction", 0.5))))
    max_rare_allowed = int(max_rare_fraction * len(seq))
    rare_indices = [
        idx for idx, it in enumerate(seq)
        if q_counts.get(str(it["question_id"]), 0) < rare_threshold
    ]
    rare_overage = max(0, len(rare_indices) - max_rare_allowed)
    max_repairs = int(round(len(seq) * repair_fraction))
    repaired = 0
    if rare_overage > 0 and max_repairs > 0:
        rare_indices.sort(key=lambda idx: q_counts.get(str(seq[idx]["question_id"]), 0))
        for idx in rare_indices[: min(rare_overage, max_repairs)]:
            old = seq[idx]
            replacement = _replacement_question(
                qb,
                [str(c) for c in old.get("concept_ids", [])],
                q_counts,
                rare_threshold,
                rng,
            )
            if replacement is None:
                continue
            seq[idx].update({
                "question_id": replacement["qid"],
                "concept_ids": replacement["knowledge_points"],
                "skill_iids": replacement.get("skill_iids", []),
                "difficulty": replacement.get("difficulty", old.get("difficulty", "")),
                "source": "synthetic",
            })
            repaired += 1
    simulator._calibrate_sequence_accuracy(seq)
    return {"repaired_questions": float(repaired)}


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
    profiles, q_counts, behavior_style = _real_behavior_profiles(processed_dir)
    style_cfg = student_cfg.get("style", {})
    behavior_style["style_strength"] = float(style_cfg.get("style_strength", 0.75))
    behavior_style["transition_prob"] = float(style_cfg.get("transition_prob", 0.65))
    behavior_style["transition_dropout"] = float(style_cfg.get("transition_dropout", 0.0))
    behavior_style["accuracy_calibration_strength"] = float(style_cfg.get("accuracy_calibration_strength", 0.0))
    focus_cfg = student_cfg.get("focus_concepts", {})
    behavior_style["focus_concepts"] = _focus_concepts(behavior_style, focus_cfg)
    behavior_style["focus_concept_prob"] = float(focus_cfg.get("probability", 0.0))
    sampler_report = _weighted_question_patch(qb, q_counts, behavior_style, student_cfg.get("sampler", {}), rng)
    behavior_style["_qc_question_counts"] = Counter({
        str(k): int(v) for k, v in behavior_style.get("question_counts", {}).items()
    })
    behavior_style["_qc_transition_sets"] = {
        str(k): {str(qid) for qid, _ in values}
        for k, values in behavior_style.get("question_transitions", {}).items()
    }
    num_students = int(student_cfg.get("num_students", len(profiles)))
    max_len = int(student_cfg.get("max_sequence_length", dataset.get("max_seq_len", 200)))
    out_dir = ensure_dir(processed_dir / "synthetic")
    out_path = out_dir / "synthetic_sequences.jsonl"
    csv_path = out_dir / "synthetic_interactions.csv"
    tmp_out_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_csv_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    tmp_report_path = (out_dir / "synthetic_generation_report.json").with_suffix(".json.tmp")
    syn_q_counts: Counter[str] = Counter()
    syn_c_counts: Counter[str] = Counter()
    syn_correct = 0
    syn_total = 0
    qc_cfg = student_cfg.get("quality_control", {})
    qc_enabled = bool(qc_cfg.get("enabled", False))
    qc_max_attempts = max(1, int(qc_cfg.get("max_resample_attempts", 1)))
    qc_repair = bool(qc_cfg.get("repair", True))
    qc_checked = 0
    qc_accepted_first = 0
    qc_resampled = 0
    qc_repaired = 0
    qc_failed_after_repair = 0
    qc_metric_sums: Counter[str] = Counter()
    with tmp_out_path.open("w", encoding="utf-8") as f, tmp_csv_path.open("w", encoding="utf-8", newline="") as csv_f:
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
            seq_len = max(2, min(max_len, sampled_len))
            simulator: StudentSimulator | None = None
            seq: List[Dict[str, Any]] = []
            accepted = False
            best_seq: List[Dict[str, Any]] = []
            best_simulator: StudentSimulator | None = None
            best_score = float("inf")
            for attempt in range(qc_max_attempts if qc_enabled else 1):
                simulator = StudentSimulator(kg, rng, target_accuracy=target_accuracy, behavior_style=behavior_style)
                candidate = simulator.generate_sequence(qb, seq_len)
                if not qc_enabled:
                    seq = candidate
                    accepted = True
                    break
                ok, metrics = _sequence_quality(candidate, target_accuracy, behavior_style, qc_cfg)
                score = (
                    metrics.get("accuracy_gap", 0.0)
                    + max(0.0, metrics.get("rare_question_fraction", 0.0) - float(qc_cfg.get("max_rare_question_fraction", 1.0)))
                    + max(0.0, float(qc_cfg.get("min_known_transition_fraction", 0.0)) - metrics.get("known_transition_fraction", 0.0))
                    + max(0.0, metrics.get("repeat_question_fraction", 0.0) - float(qc_cfg.get("max_repeat_question_fraction", 1.0)))
                )
                if score < best_score:
                    best_score = score
                    best_seq = candidate
                    best_simulator = simulator
                if ok:
                    seq = candidate
                    accepted = True
                    if attempt == 0:
                        qc_accepted_first += 1
                    else:
                        qc_resampled += 1
                    break
            if not accepted:
                seq = best_seq
                simulator = best_simulator
                if simulator is None:
                    raise RuntimeError("Student simulator was not created during synthetic generation")
                if qc_enabled and qc_repair:
                    repair_metrics = _repair_sequence_quality(seq, qb, simulator, behavior_style, qc_cfg, rng)
                    qc_repaired += int(repair_metrics.get("repaired_questions", 0.0) > 0.0)
                ok, metrics = _sequence_quality(seq, target_accuracy, behavior_style, qc_cfg) if qc_enabled else (True, {})
                if not ok:
                    qc_failed_after_repair += 1
            if simulator is None:
                raise RuntimeError("Student simulator was not created during synthetic generation")
            if qc_enabled:
                qc_checked += 1
                _, final_metrics = _sequence_quality(seq, target_accuracy, behavior_style, qc_cfg)
                for key, value in final_metrics.items():
                    qc_metric_sums[key] += float(value)
            for it in seq:
                it["student_id"] = f"synthetic_{sid}"
                syn_q_counts[str(it["question_id"])] += 1
                syn_correct += int(it["correct"])
                syn_total += 1
                for concept in it.get("concept_ids", []):
                    syn_c_counts[str(concept)] += 1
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
    report = {
        "dataset": dataset.get("name", ""),
        "num_synthetic_students": num_students,
        "num_synthetic_interactions": syn_total,
        "synthetic_accuracy": syn_correct / max(syn_total, 1),
        "sampler": sampler_report,
        "focus_concepts": behavior_style.get("focus_concepts", []),
        "train_question_coverage": len(q_counts),
        "synthetic_question_coverage": len(syn_q_counts),
        "synthetic_concept_coverage": len(syn_c_counts),
        "quality_control": {
            "enabled": qc_enabled,
            "checked_sequences": qc_checked,
            "accepted_first_try": qc_accepted_first,
            "accepted_after_resample": qc_resampled,
            "repaired_sequences": qc_repaired,
            "failed_after_repair": qc_failed_after_repair,
            "mean_metrics": {
                key: value / max(qc_checked, 1)
                for key, value in sorted(qc_metric_sums.items())
            },
        },
        "config": student_cfg,
    }
    tmp_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_out_path.replace(out_path)
    tmp_csv_path.replace(csv_path)
    tmp_report_path.replace(out_dir / "synthetic_generation_report.json")


def main() -> None:
    args = parse_config_arg("Run L-HAKT Student Agent")
    generate_synthetic(load_config(args.config))


if __name__ == "__main__":
    main()
