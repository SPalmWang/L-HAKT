import json
import math
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import ensure_dir, load_config, parse_config_arg
from src.llm.client import LLMClient, LLMError
from src.llm.local_vl import LocalVLClient
from src.llm.prompts import teacher_text_prompt


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required processed file not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _difficulty_from_stats(correct: int, total: int) -> float:
    acc = correct / max(total, 1)
    return float(max(1.0, min(5.0, 5.0 - 4.0 * acc)))


def _image_question_id(image_path: str) -> str:
    return Path(image_path).stem.split("_", 1)[0]


def _statistical_teacher(questions: List[Dict[str, Any]], interactions: List[Dict[str, Any]]) -> Dict[str, Any]:
    q_total: Counter[str] = Counter()
    q_correct: Counter[str] = Counter()
    c_total: Counter[str] = Counter()
    c_correct: Counter[str] = Counter()
    cooccur: Counter[Tuple[str, str]] = Counter()
    transitions: Counter[Tuple[str, str]] = Counter()
    by_student: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in interactions:
        qid = str(it["question_id"])
        q_total[qid] += 1
        q_correct[qid] += int(it["correct"])
        concepts = [str(c) for c in it.get("concept_ids", [])]
        for c in concepts:
            c_total[c] += 1
            c_correct[c] += int(it["correct"])
        for i, a in enumerate(concepts):
            for b in concepts[i + 1:]:
                if a != b:
                    cooccur[tuple(sorted((a, b)))] += 1
        by_student[str(it["student_id"])].append(it)
    for seq in by_student.values():
        seq.sort(key=lambda x: x.get("timestamp", 0))
        last_concepts: List[str] = []
        for it in seq:
            cur = [str(c) for c in it.get("concept_ids", [])]
            for a in last_concepts:
                for b in cur:
                    if a != b:
                        transitions[(a, b)] += 1
            last_concepts = cur

    q_meta = {}
    for q in questions:
        qid = str(q["question_id"])
        concepts = [str(c) for c in q.get("concept_ids", [])]
        q_meta[qid] = {
            "question_id": qid,
            "image_question_id": str(q.get("image_question_id", "")),
            "image_path": q.get("image_path", ""),
            "knowledge_points": concepts,
            "hierarchy": [],
            "dependencies": [],
            "difficulty": _difficulty_from_stats(q_correct[qid], q_total[qid]),
            "source": "statistical",
        }
    concept_score: Dict[str, float] = {}
    max_freq_log = math.log1p(max(c_total.values())) if c_total else 1.0
    for c in c_total:
        acc = c_correct[c] / max(c_total[c], 1)
        freq = math.log1p(c_total[c])
        out_w = sum(w for (a, _), w in transitions.items() if a == c)
        in_w = sum(w for (_, b), w in transitions.items() if b == c)
        transition_depth = in_w / max(in_w + out_w, 1)
        concept_score[c] = 0.45 * (1.0 - acc) + 0.35 * transition_depth - 0.20 * (freq / max(max_freq_log, 1e-6))
    sorted_concepts = sorted(concept_score, key=lambda c: concept_score[c])
    concept_level: Dict[str, int] = {}
    for rank, c in enumerate(sorted_concepts):
        frac = rank / max(len(sorted_concepts) - 1, 1)
        concept_level[c] = min(4, max(1, int(frac * 4) + 1))
    concept_meta = {}
    for c in c_total:
        concept_meta[c] = {
            "concept_id": c,
            "empirical_accuracy": c_correct[c] / max(c_total[c], 1),
            "frequency": c_total[c],
            "level": concept_level.get(c, 1),
            "hierarchy_score": concept_score.get(c, 0.0),
        }
    edges = []
    for (a, b), w in cooccur.items():
        if w >= 2:
            edges.append({"source": a, "target": b, "type": "cooccur", "weight": int(w)})
    for (a, b), w in transitions.items():
        if w >= 2:
            edges.append({"source": a, "target": b, "type": "behavior_transition", "weight": int(w)})
            if concept_level.get(a, 1) < concept_level.get(b, 1):
                edges.append({"source": a, "target": b, "type": "hierarchy_dependency", "weight": int(w)})
    for qid, meta in q_meta.items():
        concepts = meta.get("knowledge_points", [])
        if concepts:
            levels = [concept_level.get(c, 1) for c in concepts]
            meta["knowledge_levels"] = levels
            meta["difficulty"] = float(max(meta["difficulty"], sum(levels) / len(levels)))
    return {"questions": q_meta, "concepts": concept_meta, "concept_edges": edges}


def _load_image_parse_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    if not cache_path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for line_no, line in enumerate(cache_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row.get("question_id") or row.get("image_question_id") or "")
        if not qid:
            raise ValueError(f"Image parse cache row {line_no} lacks question_id: {cache_path}")
        out[qid] = row
    return out


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _skill_key(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip()).lower()


def _skill_id(name: str, registry: Dict[str, str]) -> str:
    key = _skill_key(name)
    if not key:
        raise ValueError("Empty skill name cannot be registered")
    if key not in registry:
        if str(name).isdigit():
            registry[key] = str(name)
        else:
            registry[key] = f"llm_{len(registry) + 1:05d}"
    return registry[key]


def _hierarchy_pairs(meta: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    pairs: Dict[str, Tuple[str, str]] = {}
    for rel in meta.get("hierarchy", []) + meta.get("dependencies", []):
        parent = str(rel.get("parent") or rel.get("source") or "").strip()
        child = str(rel.get("child") or rel.get("target") or "").strip()
        if parent and child:
            pairs[_skill_key(child)] = (parent, str(rel.get("type") or "hierarchy"))
    return pairs


def _export_teacher_csvs(artifacts: Dict[str, Any], out_dir: Path) -> None:
    registry: Dict[str, str] = {}
    skill_rows: Dict[str, Dict[str, Any]] = {}
    q_skill_path = out_dir / "teacher_question_skill_hierarchy.csv"
    edge_path = out_dir / "teacher_concept_edges.csv"
    node_path = out_dir / "teacher_skill_nodes.csv"
    image_csv_path = out_dir / "image_parses.csv"

    with q_skill_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question_id", "skill_iid", "skill_name", "skill_level",
                "parent_skill_iid", "parent_skill_name", "relation_type",
                "difficulty", "source", "image_path", "hierarchy_json", "dependencies_json",
            ],
        )
        writer.writeheader()
        for qid, meta in sorted(artifacts.get("questions", {}).items(), key=lambda kv: str(kv[0])):
            hierarchy = _hierarchy_pairs(meta)
            for skill_name in meta.get("knowledge_points", []):
                skill_name = str(skill_name)
                sid = _skill_id(skill_name, registry)
                parent_name, rel_type = hierarchy.get(_skill_key(skill_name), ("", "question_skill"))
                parent_id = _skill_id(parent_name, registry) if parent_name else ""
                level = artifacts.get("concepts", {}).get(skill_name, {}).get("level", 1 if parent_name else 0)
                skill_rows[sid] = {
                    "skill_iid": sid,
                    "skill_name": skill_name,
                    "source": meta.get("source", ""),
                }
                if parent_name:
                    skill_rows[parent_id] = {
                        "skill_iid": parent_id,
                        "skill_name": parent_name,
                        "source": meta.get("source", ""),
                    }
                writer.writerow({
                    "question_id": str(meta.get("question_id") or qid),
                    "skill_iid": sid,
                    "skill_name": skill_name,
                    "skill_level": level,
                    "parent_skill_iid": parent_id,
                    "parent_skill_name": parent_name,
                    "relation_type": rel_type,
                    "difficulty": meta.get("difficulty", ""),
                    "source": meta.get("source", ""),
                    "image_path": meta.get("image_path", ""),
                    "hierarchy_json": json.dumps(meta.get("hierarchy", []), ensure_ascii=False),
                    "dependencies_json": json.dumps(meta.get("dependencies", []), ensure_ascii=False),
                })

    with edge_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source_skill_iid", "source_skill_name", "target_skill_iid", "target_skill_name", "edge_type", "weight"])
        writer.writeheader()
        for edge in artifacts.get("concept_edges", []):
            src, tgt = str(edge["source"]), str(edge["target"])
            src_id = _skill_id(src, registry)
            tgt_id = _skill_id(tgt, registry)
            skill_rows[src_id] = {"skill_iid": src_id, "skill_name": src, "source": edge.get("type", "")}
            skill_rows[tgt_id] = {"skill_iid": tgt_id, "skill_name": tgt, "source": edge.get("type", "")}
            writer.writerow({
                "source_skill_iid": src_id,
                "source_skill_name": src,
                "target_skill_iid": tgt_id,
                "target_skill_name": tgt,
                "edge_type": edge.get("type", ""),
                "weight": edge.get("weight", 1),
            })
        for meta in artifacts.get("questions", {}).values():
            for rel in meta.get("hierarchy", []) + meta.get("dependencies", []):
                src = str(rel.get("parent") or rel.get("source") or "").strip()
                tgt = str(rel.get("child") or rel.get("target") or "").strip()
                if src and tgt:
                    src_id = _skill_id(src, registry)
                    tgt_id = _skill_id(tgt, registry)
                    skill_rows[src_id] = {"skill_iid": src_id, "skill_name": src, "source": meta.get("source", "")}
                    skill_rows[tgt_id] = {"skill_iid": tgt_id, "skill_name": tgt, "source": meta.get("source", "")}
                    writer.writerow({
                        "source_skill_iid": src_id,
                        "source_skill_name": src,
                        "target_skill_iid": tgt_id,
                        "target_skill_name": tgt,
                        "edge_type": rel.get("type", "llm_hierarchy"),
                        "weight": rel.get("weight", 1),
                    })

    with node_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["skill_iid", "skill_name", "source"])
        writer.writeheader()
        for row in sorted(skill_rows.values(), key=lambda r: str(r["skill_iid"])):
            writer.writerow(row)

    with image_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question_id", "image_question_id", "image_path", "question_text",
                "knowledge_points_json", "hierarchy_json", "dependencies_json",
                "difficulty", "source",
            ],
        )
        writer.writeheader()
        for qid, meta in sorted(artifacts.get("questions", {}).items(), key=lambda kv: str(kv[0])):
            if meta.get("image_path"):
                writer.writerow({
                    "question_id": str(meta.get("question_id") or qid),
                    "image_question_id": meta.get("image_question_id", ""),
                    "image_path": meta.get("image_path", ""),
                    "question_text": meta.get("question_text", ""),
                    "knowledge_points_json": json.dumps(meta.get("knowledge_points", []), ensure_ascii=False),
                    "hierarchy_json": json.dumps(meta.get("hierarchy", []), ensure_ascii=False),
                    "dependencies_json": json.dumps(meta.get("dependencies", []), ensure_ascii=False),
                    "difficulty": meta.get("difficulty", ""),
                    "source": meta.get("source", ""),
                })


def run_teacher(cfg: Dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    processed_dir = Path(dataset["processed_dir"])
    out_dir = ensure_dir(processed_dir / "teacher")
    questions = json.loads((processed_dir / "questions.json").read_text(encoding="utf-8"))
    train_interactions_path = processed_dir / "train_interactions.jsonl"
    interactions = _read_jsonl(train_interactions_path if train_interactions_path.exists() else processed_dir / "interactions.jsonl")

    artifacts = _statistical_teacher(questions, interactions)
    llm_cfg = cfg.get("llm", {})
    has_text = bool(dataset.get("has_text", False))
    has_image = bool(dataset.get("has_image", False))

    if has_image:
        image_dir = Path(dataset.get("image_dir", ""))
        if not image_dir.exists():
            raise FileNotFoundError(f"Eedi/Nips image_dir does not exist; refusing to create it: {image_dir}")
        if llm_cfg.get("mode") == "hf_local":
            limit = llm_cfg.get("image_parse_limit")
            limit = None if limit in (None, "null", "none") else int(limit)
            cache_path = out_dir / "image_parses.jsonl"
            errors_path = out_dir / "image_parse_errors.jsonl"
            parsed_cache = _load_image_parse_cache(cache_path)
            for qid, cached in parsed_cache.items():
                if qid in artifacts["questions"] and cached.get("status") == "parsed":
                    artifacts["questions"][qid].update(cached["metadata"])
            try:
                parsed = sum(1 for row in parsed_cache.values() if row.get("status") == "parsed")
                attempted_now = 0
                retries = int(llm_cfg.get("image_retry", 2))
                total_images = sum(1 for q in questions if q.get("image_path"))
                print(f"[teacher] image parse cache={parsed}, total={total_images}, limit={limit}", flush=True)
                vl = None if parsed >= total_images and limit is None else LocalVLClient(llm_cfg)
                for q in questions:
                    if q.get("image_path"):
                        image_qid = _image_question_id(q["image_path"])
                        if image_qid != str(q["question_id"]):
                            raise ValueError(
                                f"Image filename/question_id mismatch: image={q['image_path']}, "
                                f"image_question_id={image_qid}, question_id={q['question_id']}"
                            )
                        if image_qid in parsed_cache and parsed_cache[image_qid].get("status") == "parsed":
                            continue
                        last_exc: Exception | None = None
                        for _ in range(retries + 1):
                            try:
                                if vl is None:
                                    raise RuntimeError("VL client was not initialized because all images were cached")
                                data = vl.parse_image(q["image_path"])
                                normalized = _normalize_llm_output(q, data, "hf_local_vl")
                                normalized["question_id"] = image_qid
                                normalized["image_question_id"] = image_qid
                                normalized["image_path"] = q["image_path"]
                                artifacts["questions"][image_qid].update(normalized)
                                _append_jsonl(cache_path, {
                                    "question_id": image_qid,
                                    "image_question_id": image_qid,
                                    "image_path": q["image_path"],
                                    "status": "parsed",
                                    "metadata": normalized,
                                })
                                parsed += 1
                                attempted_now += 1
                                if attempted_now == 1 or attempted_now % 10 == 0 or parsed == total_images:
                                    print(f"[teacher] parsed image {parsed}/{total_images}: question_id={image_qid}", flush=True)
                                last_exc = None
                                break
                            except Exception as exc:
                                last_exc = exc
                        if last_exc is not None:
                            row = {
                                "question_id": image_qid,
                                "image_question_id": image_qid,
                                "image_path": q["image_path"],
                                "status": "failed",
                                "error": f"{type(last_exc).__name__}: {last_exc}",
                            }
                            _append_jsonl(errors_path, row)
                            if not bool(llm_cfg.get("continue_on_image_error", False)):
                                raise RuntimeError(f"Image parse failed for question_id={image_qid}: {last_exc}") from last_exc
                        if limit is not None and parsed >= limit:
                            break
                artifacts["image_parsing"] = {"status": "parsed", "parsed": parsed, "attempted_now": attempted_now, "limit": limit}
            except Exception as exc:
                if bool(llm_cfg.get("skip_on_vl_error", True)):
                    artifacts["image_parsing"] = {
                        "status": "skipped",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "policy": "No image semantics were fabricated; statistical question-concept behavior features are used.",
                    }
                else:
                    raise

    if has_text and llm_cfg.get("mode") == "api":
        client = LLMClient(llm_cfg, dataset["name"], processed_dir / "llm_cache")
        for q in questions:
            text = (q.get("question_text") or "").strip()
            if not text:
                continue
            prompt = teacher_text_prompt(q)
            data = client.call_json(str(q["question_id"]), prompt, context=q)
            artifacts["questions"][str(q["question_id"])].update(_normalize_llm_output(q, data, "llm_text"))

    with (out_dir / "teacher_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts, f, ensure_ascii=False, indent=2)
    _export_teacher_csvs(artifacts, out_dir)


def _normalize_llm_output(question: Dict[str, Any], data: Dict[str, Any], source: str) -> Dict[str, Any]:
    if data is None:
        raise LLMError(f"LLM returned None for question {question.get('question_id')}")
    kps = data.get("knowledge_points", [])
    if not isinstance(kps, list):
        raise LLMError(f"knowledge_points must be list for question {question.get('question_id')}: {data}")
    difficulty = float(data.get("difficulty", 3.0))
    if not math.isfinite(difficulty):
        raise LLMError(f"Non-finite difficulty for question {question.get('question_id')}: {difficulty}")
    return {
        "question_id": str(question.get("image_question_id") or question.get("question_id")),
        "image_question_id": str(question.get("image_question_id", "")),
        "knowledge_points": [str(x) for x in kps],
        "hierarchy": data.get("hierarchy", []),
        "dependencies": data.get("dependencies", []),
        "difficulty": max(1.0, min(5.0, difficulty)),
        "question_text": data.get("question_text", question.get("question_text", "")),
        "source": source,
    }


def main() -> None:
    args = parse_config_arg("Run L-HAKT Teacher Agent")
    run_teacher(load_config(args.config))


if __name__ == "__main__":
    main()
