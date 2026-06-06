import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from src.config import ensure_dir, load_config, parse_config_arg, set_seed


def _read_q2c(path: Path) -> Dict[str, List[str]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    q_col = "ques" if "ques" in df.columns else "exer_id"
    c_col = "skill" if "skill" in df.columns else "cpt_seq"
    q2c: Dict[str, List[str]] = defaultdict(list)
    for _, row in df.iterrows():
        qid = str(row[q_col])
        raw = row[c_col]
        if pd.isna(raw):
            continue
        if isinstance(raw, str):
            raw = raw.strip().strip("[]")
            vals = [x.strip().strip("'\"") for x in raw.split(",") if x.strip()]
        else:
            vals = [str(int(raw))]
        q2c[qid].extend(vals)
    return {q: sorted(set(cs), key=str) for q, cs in q2c.items()}


def _read_three_line_sequences(path: Path, q2c: Dict[str, List[str]], source: str) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) % 3 != 0:
        raise ValueError(f"Three-line KT file has invalid line count: {path}, lines={len(lines)}")
    out: List[Dict[str, Any]] = []
    sid_base = path.stem
    for idx in range(0, len(lines), 3):
        seq_len = int(float(lines[idx]))
        qids = [x.strip() for x in lines[idx + 1].split(",") if x.strip()]
        labels = [int(float(x.strip())) for x in lines[idx + 2].split(",") if x.strip()]
        if seq_len != len(qids) or seq_len != len(labels):
            raise ValueError(f"Length mismatch in {path} at block {idx // 3}: declared={seq_len}, q={len(qids)}, y={len(labels)}")
        interactions = []
        for t, (qid, correct) in enumerate(zip(qids, labels)):
            interactions.append({
                "student_id": f"{sid_base}_{idx // 3}",
                "question_id": qid,
                "concept_ids": q2c.get(qid, []),
                "correct": correct,
                "timestamp": t,
                "question_text": "",
                "image_path": "",
                "source": source,
            })
        out.append({"student_id": f"{sid_base}_{idx // 3}", "interactions": interactions, "source": source})
    return out


def _read_inter_csv(path: Path, q2c: Dict[str, List[str]], source: str) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    sid_col = "student_id" if "student_id" in df.columns else "stu_id:token" if "stu_id:token" in df.columns else "stu_id"
    q_col = "question_id" if "question_id" in df.columns else "exer_id:token" if "exer_id:token" in df.columns else "exer_id"
    y_col = "correct" if "correct" in df.columns else "label:float" if "label:float" in df.columns else "label"
    t_col = "timestamp" if "timestamp" in df.columns else "start_timestamp:float" if "start_timestamp:float" in df.columns else None
    if sid_col not in df.columns or q_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Interaction CSV missing required columns: {path}")
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, row in df.iterrows():
        sid = str(row[sid_col])
        qid = str(row[q_col])
        grouped[sid].append({
            "student_id": sid,
            "question_id": qid,
            "concept_ids": q2c.get(qid, []),
            "correct": int(float(row[y_col])),
            "timestamp": float(row[t_col]) if t_col else idx,
            "question_text": "",
            "image_path": "",
            "source": source,
        })
    out = []
    for sid, interactions in grouped.items():
        interactions.sort(key=lambda x: x["timestamp"])
        out.append({"student_id": sid, "interactions": interactions, "source": source})
    return out


def _filter_sequence(
    seq: Dict[str, Any],
    drop_missing_concepts: bool,
) -> Dict[str, Any]:
    out = dict(seq)
    interactions = []
    for it in seq.get("interactions", []):
        concepts = [str(c) for c in it.get("concept_ids", []) if str(c) != ""]
        if drop_missing_concepts and not concepts:
            continue
        row = dict(it)
        row["concept_ids"] = concepts
        interactions.append(row)
    out["interactions"] = interactions
    return out


def _student_sample(
    rows: List[Dict[str, Any]],
    sample_students: int | None,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    if not sample_students or sample_students <= 0 or len(rows) <= sample_students:
        return rows
    selected = set(rng.sample([str(row["student_id"]) for row in rows], sample_students))
    return [row for row in rows if str(row["student_id"]) in selected]


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_question_texts(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    q_candidates = ["question_id", "exer_id", "exer_id:token", "ques", "QuizId"]
    text_candidates = ["question_text", "text", "content", "body", "QuestionText", "question"]
    q_col = next((c for c in q_candidates if c in df.columns), None)
    t_col = next((c for c in text_candidates if c in df.columns), None)
    if not q_col or not t_col:
        return {}
    return {str(row[q_col]): str(row[t_col]) for _, row in df.iterrows() if not pd.isna(row[t_col])}


def _index_images(image_dir: Path) -> Dict[str, str]:
    if not image_dir.exists():
        return {}
    out = {}
    for path in image_dir.iterdir():
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            qid = path.stem.split("_", 1)[0]
            out.setdefault(qid, str(path))
            out.setdefault(path.stem, str(path))
    return out


def _question_id_from_image_path(image_path: str) -> str:
    return Path(image_path).stem.split("_", 1)[0]


def _chunk_sequence(seq: Dict[str, Any], max_len: int, min_len: int) -> List[Dict[str, Any]]:
    interactions = seq["interactions"]
    chunks: List[Dict[str, Any]] = []
    for chunk_idx, start in enumerate(range(0, len(interactions), max_len)):
        chunk = interactions[start:start + max_len]
        if len(chunk) < min_len:
            continue
        sid = f"{seq['student_id']}_chunk{chunk_idx}" if len(interactions) > max_len else str(seq["student_id"])
        chunk_rows = []
        for local_t, it in enumerate(chunk):
            row = dict(it)
            row["student_id"] = sid
            row["timestamp"] = local_t
            chunk_rows.append(row)
        chunks.append({"student_id": sid, "interactions": chunk_rows, "source": seq.get("source", "real")})
    return chunks


def preprocess(cfg: Dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    raw_dir = Path(dataset["raw_dir"])
    processed_dir = ensure_dir(dataset["processed_dir"])
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    q2c = _read_q2c(Path(dataset.get("q2c_path", "")) if dataset.get("q2c_path") else raw_dir / dataset.get("q2c_file", ""))
    split_sequences: Dict[str, List[Dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    split_mode = str(dataset.get("split_mode", "configured")).lower()
    prefer_inter_file = bool(dataset.get("prefer_inter_file", False))
    has_sequence_splits = any(dataset.get(f"{split}_sequence_file") for split in ("train", "valid", "test"))
    inter_file = dataset.get("inter_file")
    use_inter_file = bool(inter_file and (prefer_inter_file or not has_sequence_splits))
    if use_inter_file:
        split_sequences["train"].extend(_read_inter_csv(raw_dir / inter_file, q2c, "real"))
        has_sequence_splits = False
    else:
        for split in ("train", "valid", "test"):
            seq_file = dataset.get(f"{split}_sequence_file")
            if seq_file:
                split_sequences[split].extend(_read_three_line_sequences(raw_dir / seq_file, q2c, "real"))
    if not any(split_sequences.values()):
        raise FileNotFoundError(f"No supported KT files found for dataset {dataset['name']} in {raw_dir}")

    question_texts = {}
    if dataset.get("questions_file"):
        question_texts = _read_question_texts(raw_dir / dataset["questions_file"])
    image_map = _index_images(Path(dataset.get("image_dir", ""))) if dataset.get("image_dir") else {}

    seed = int(cfg.get("training", {}).get("seed", dataset.get("seed", 42)))
    set_seed(seed)
    rng = random.Random(seed)
    min_len = int(dataset.get("min_seq_len", 3))
    max_len = int(dataset.get("max_seq_len", 200))
    valid_ratio = float(dataset.get("valid_ratio", 0.1))
    drop_missing_concepts = bool(dataset.get("drop_missing_concepts", False))
    min_interactions_per_student = int(dataset.get("min_interactions_per_student", 0))
    sample_students = dataset.get("sample_students")
    sample_students = None if sample_students in (None, "null", "none", 0) else int(sample_students)

    for split, rows in list(split_sequences.items()):
        filtered = []
        for seq in rows:
            seq = _filter_sequence(seq, drop_missing_concepts)
            if len(seq["interactions"]) < max(min_len, min_interactions_per_student):
                continue
            filtered.append(seq)
        split_sequences[split] = filtered
    if not any(split_sequences.values()):
        raise ValueError(f"All sequences filtered out by min_seq_len={min_len}")

    if split_mode in {"paper_user_prefix", "user_prefix_8_2"}:
        pool = split_sequences["train"] + split_sequences["valid"] + split_sequences["test"]
        pool = _student_sample(pool, sample_students, rng)
        train_rows: List[Dict[str, Any]] = []
        valid_rows: List[Dict[str, Any]] = []
        for seq in pool:
            interactions = list(seq["interactions"])
            if len(interactions) < max(min_len * 2, min_interactions_per_student):
                continue
            split_at = int(len(interactions) * float(dataset.get("train_ratio", 0.8)))
            split_at = max(min_len, min(split_at, len(interactions) - min_len))
            sid = str(seq["student_id"])
            train_rows.append({
                "student_id": f"{sid}_train",
                "interactions": interactions[:split_at],
                "source": seq.get("source", "real"),
            })
            valid_rows.append({
                "student_id": f"{sid}_valid",
                "interactions": interactions[split_at:],
                "source": seq.get("source", "real"),
            })
        if not train_rows or not valid_rows:
            raise ValueError("paper_user_prefix split produced empty train or valid rows")
        split_sequences = {
            "train": train_rows,
            "valid": valid_rows,
            "test": valid_rows,
        }
        has_sequence_splits = False
    elif split_mode in {"paper_8_2", "random_8_2"}:
        pool = split_sequences["train"] + split_sequences["valid"] + split_sequences["test"]
        pool = _student_sample(pool, sample_students, rng)
        rng.shuffle(pool)
        n = len(pool)
        if n < 2:
            raise ValueError(f"Need at least two students after filtering for paper_8_2 split, got {n}")
        n_train = max(1, int(n * float(dataset.get("train_ratio", 0.8))))
        split_sequences = {
            "train": pool[:n_train],
            "valid": pool[n_train:],
            "test": pool[n_train:],
        }
        has_sequence_splits = False
    elif not has_sequence_splits:
        train_pool = list(split_sequences["train"])
        train_pool = _student_sample(train_pool, sample_students, rng)
        rng.shuffle(train_pool)
        n = len(train_pool)
        train_ratio = float(dataset.get("train_ratio", 0.8))
        n_train = max(1, int(n * train_ratio))
        n_valid = max(1, int(n * valid_ratio)) if n >= 3 else 0
        split_sequences = {
            "train": train_pool[:n_train],
            "valid": train_pool[n_train:n_train + n_valid],
            "test": train_pool[n_train + n_valid:],
        }
    elif split_sequences["train"] and not split_sequences["valid"]:
        train_pool = list(split_sequences["train"])
        train_pool = _student_sample(train_pool, sample_students, rng)
        rng.shuffle(train_pool)
        n_valid = max(1, int(len(train_pool) * valid_ratio)) if len(train_pool) >= 3 else 0
        split_sequences["valid"] = train_pool[:n_valid]
        split_sequences["train"] = train_pool[n_valid:] or train_pool[:1]

    for split, rows in list(split_sequences.items()):
        chunked = []
        for seq in rows:
            chunked.extend(_chunk_sequence(seq, max_len, min_len))
        split_sequences[split] = chunked
    splits = split_sequences
    if not splits["test"]:
        splits["test"] = splits["valid"] or splits["train"][:1]

    sequences = splits["train"] + splits["valid"] + splits["test"]
    flat = [it for seq in sequences for it in seq["interactions"]]
    train_flat = [it for seq in splits["train"] for it in seq["interactions"]]
    questions: Dict[str, Dict[str, Any]] = {}
    for it in flat:
        qid = it["question_id"]
        if qid in question_texts:
            it["question_text"] = question_texts[qid]
        if qid in image_map:
            it["image_path"] = image_map[qid]
            it["image_question_id"] = _question_id_from_image_path(image_map[qid])
            if it["image_question_id"] != qid:
                raise ValueError(
                    f"Image filename/question_id mismatch: image={image_map[qid]}, "
                    f"image_question_id={it['image_question_id']}, question_id={qid}"
                )
        questions.setdefault(qid, {
            "question_id": qid,
            "image_question_id": it.get("image_question_id", ""),
            "concept_ids": it["concept_ids"],
            "question_text": it.get("question_text", ""),
            "image_path": it.get("image_path", ""),
        })

    for name, rows in splits.items():
        _write_jsonl(processed_dir / f"{name}.jsonl", rows)
    _write_jsonl(processed_dir / "sequences.jsonl", sequences)
    _write_jsonl(processed_dir / "interactions.jsonl", flat)
    _write_jsonl(processed_dir / "train_interactions.jsonl", train_flat)
    with (processed_dir / "questions.json").open("w", encoding="utf-8") as f:
        json.dump(list(questions.values()), f, ensure_ascii=False, indent=2)
    with (processed_dir / "q2c.json").open("w", encoding="utf-8") as f:
        json.dump(q2c, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_config_arg("Preprocess KT data for L-HAKT")
    preprocess(load_config(args.config))


if __name__ == "__main__":
    main()
