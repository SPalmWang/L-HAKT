import csv
import json
import random
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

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
    sid_col = next((c for c in ("student_id", "stu_id:token", "stu_id", "UserId", "user_id") if c in df.columns), "stu_id")
    q_col = next((c for c in ("question_id", "exer_id:token", "exer_id", "QuestionId", "problem_id") if c in df.columns), "exer_id")
    y_col = next((c for c in ("correct", "label:float", "label", "IsCorrect") if c in df.columns), "label")
    t_col = next((c for c in ("timestamp", "start_timestamp:float", "order_id:token", "AnswerId", "start_time") if c in df.columns), None)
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


def _skill_values(raw: Any, separator: str = "_") -> List[str]:
    if pd.isna(raw):
        return []
    text = str(raw).strip()
    if not text or text.lower() == "nan":
        return []
    return [x.strip() for x in text.split(separator) if x.strip()]


def _read_reference_style_csv(
    path: Path,
    dataset: Dict[str, Any],
    source: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    if not path.exists():
        return [], {}
    cfg = dataset.get("reference_style", dataset.get("mikt_style", {}))
    user_col = str(cfg.get("user_col", "user_id"))
    question_col = str(cfg.get("question_col", "problem_id"))
    skill_col = str(cfg.get("skill_col", "skill_id"))
    correct_col = str(cfg.get("correct_col", "correct"))
    order_col = str(cfg.get("order_col", "order_id"))
    timestamp_col = str(cfg.get("timestamp_col", order_col))
    scaffold_col = str(cfg.get("scaffold_col", "original"))
    template_col = cfg.get("template_col")
    type_col = cfg.get("type_col")
    deduplicate_col = cfg.get("deduplicate_col", order_col)
    separator = str(cfg.get("skill_separator", "_"))
    remove_empty_skill = bool(cfg.get("remove_empty_skill", True))
    remove_multi_skill = bool(cfg.get("remove_multi_skill", False))
    remove_scaffold = bool(cfg.get("remove_scaffold", True))
    scaffold_keep_values = {str(v) for v in cfg.get("scaffold_keep_values", [1])}
    python_engine = bool(cfg.get("python_engine", False))
    cache_file = cfg.get("cache_file")
    cache_path = path.parent / str(cache_file) if cache_file else None

    read_path = cache_path if cache_path and cache_path.exists() else path
    usecols = [user_col, question_col, skill_col, correct_col]
    for col in (order_col, timestamp_col, scaffold_col, deduplicate_col, template_col, type_col):
        if col and col not in usecols:
            usecols.append(str(col))
    read_kwargs: Dict[str, Any] = {"usecols": usecols}
    if python_engine and read_path == path:
        read_kwargs.update({"engine": "python", "on_bad_lines": "skip"})
    else:
        read_kwargs["low_memory"] = False
    df = pd.read_csv(read_path, **read_kwargs)
    missing = [col for col in [user_col, question_col, skill_col, correct_col] if col not in df.columns]
    if missing:
        raise ValueError(f"MIKT-style CSV missing required columns {missing}: {read_path}")

    if read_path == path:
        if deduplicate_col and str(deduplicate_col) in df.columns:
            df.drop_duplicates(subset=[str(deduplicate_col)], keep="first", inplace=True)
        sort_cols = [col for col in [timestamp_col, order_col] if col and col in df.columns]
        if sort_cols:
            df.sort_values(by=sort_cols, ascending=True, inplace=True)
        if remove_empty_skill:
            df.dropna(subset=[skill_col], inplace=True)
            df = df[df[skill_col].astype(str).str.strip().ne("")]
        else:
            df[skill_col] = df[skill_col].fillna("UNK")
        if remove_multi_skill:
            df = df[~df[skill_col].astype(str).str.contains(separator, regex=False)]
        if remove_scaffold and scaffold_col in df.columns:
            df = df[df[scaffold_col].astype(str).isin(scaffold_keep_values)]
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path, index=False)

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    q2c: Dict[str, set[str]] = defaultdict(set)
    for idx, row in df.iterrows():
        qid = str(row[question_col])
        concepts = _skill_values(row[skill_col], separator=separator)
        if remove_empty_skill and not concepts:
            continue
        if remove_multi_skill and len(concepts) > 1:
            continue
        sid = str(row[user_col])
        if timestamp_col in df.columns:
            timestamp = row[timestamp_col]
        elif order_col in df.columns:
            timestamp = row[order_col]
        else:
            timestamp = idx
        timestamp_value: Any
        try:
            timestamp_value = float(timestamp)
        except (TypeError, ValueError):
            timestamp_value = str(timestamp)
        grouped[sid].append({
            "student_id": sid,
            "question_id": qid,
            "concept_ids": concepts,
            "correct": int(float(row[correct_col])),
            "timestamp": timestamp_value,
            "question_text": "",
            "image_path": "",
            "source": source,
        })
        for concept in concepts:
            q2c[qid].add(str(concept))

    out = []
    for sid, interactions in grouped.items():
        interactions.sort(key=lambda x: x["timestamp"])
        out.append({"student_id": sid, "interactions": interactions, "source": source})
    return out, {qid: sorted(values, key=str) for qid, values in q2c.items()}


def _read_excluded_question_ids(dataset: Dict[str, Any], raw_dir: Path) -> set[str]:
    filter_cfg = dataset.get("exclude_questions")
    if not filter_cfg:
        return set()
    path = raw_dir / filter_cfg["file"]
    if not path.exists():
        raise FileNotFoundError(f"exclude_questions file not found: {path}")
    q_col = str(filter_cfg.get("question_col", "problem_id"))
    flag_col = str(filter_cfg.get("flag_col", "original"))
    exclude_values = {str(v) for v in filter_cfg.get("exclude_values", [0])}
    read_kwargs: Dict[str, Any] = {"usecols": [q_col, flag_col]}
    if bool(filter_cfg.get("python_engine", False)):
        read_kwargs.update({"engine": "python", "on_bad_lines": "skip"})
    df = pd.read_csv(path, **read_kwargs)
    if q_col not in df.columns or flag_col not in df.columns:
        raise ValueError(f"exclude_questions missing columns in {path}: {q_col}, {flag_col}")
    mask = df[flag_col].astype(str).isin(exclude_values)
    return set(df.loc[mask, q_col].dropna().astype(int).astype(str))


def _filter_sequence(
    seq: Dict[str, Any],
    drop_missing_concepts: bool,
    excluded_question_ids: set[str] | None = None,
) -> Dict[str, Any]:
    out = dict(seq)
    excluded_question_ids = excluded_question_ids or set()
    interactions = []
    for it in seq.get("interactions", []):
        if str(it.get("question_id")) in excluded_question_ids:
            continue
        concepts = [str(c) for c in it.get("concept_ids", []) if str(c) != ""]
        if drop_missing_concepts and not concepts:
            continue
        row = dict(it)
        row["concept_ids"] = concepts
        interactions.append(row)
    out["interactions"] = interactions
    return out


def _deduplicate_sequence(
    seq: Dict[str, Any],
    cleaning_cfg: Dict[str, Any],
) -> tuple[Dict[str, Any], int]:
    if not bool(cleaning_cfg.get("deduplicate_records", False)):
        return seq, 0
    mode = str(cleaning_cfg.get("deduplicate_mode", "exact")).lower()
    if mode not in {"exact", "question_correct", "consecutive_question"}:
        raise ValueError(f"Unknown data_cleaning.deduplicate_mode: {mode}")

    out = dict(seq)
    cleaned = []
    seen = set()
    last_qid = None
    removed = 0
    for it in seq.get("interactions", []):
        qid = str(it.get("question_id", ""))
        concepts = tuple(str(c) for c in it.get("concept_ids", []))
        if mode == "exact":
            key = (qid, it.get("timestamp", ""), int(it.get("correct", 0)), concepts)
            duplicate = key in seen
            seen.add(key)
        elif mode == "question_correct":
            key = (qid, int(it.get("correct", 0)), concepts)
            duplicate = key in seen
            seen.add(key)
        else:
            duplicate = qid == last_qid
            last_qid = qid
        if duplicate:
            removed += 1
            continue
        cleaned.append(it)
    out["interactions"] = cleaned
    return out, removed


def _question_stats(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    total: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for seq in rows:
        for it in seq.get("interactions", []):
            qid = str(it.get("question_id"))
            total[qid] += 1
            correct[qid] += int(it.get("correct", 0))
    stats: Dict[str, Dict[str, float]] = {}
    for qid, cnt in total.items():
        acc = correct[qid] / max(cnt, 1)
        p = (correct[qid] + 0.5) / (cnt + 1.0)
        entropy = 0.0
        if 0.0 < p < 1.0:
            entropy = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0)
        stats[qid] = {"count": float(cnt), "correct": float(correct[qid]), "accuracy": acc, "entropy": entropy}
    return stats


def _select_low_frequency_unstable_questions(
    train_rows: List[Dict[str, Any]],
    cleaning_cfg: Dict[str, Any],
) -> tuple[set[str], Dict[str, Any]]:
    cfg = cleaning_cfg.get("low_frequency_unstable_questions", {})
    if not bool(cfg.get("enabled", False)):
        return set(), {"enabled": False}

    stats = _question_stats(train_rows)
    min_count = int(cfg.get("min_train_count", 5))
    acc_low = float(cfg.get("unstable_acc_low", 0.35))
    acc_high = float(cfg.get("unstable_acc_high", 0.65))
    preserve_rare_fraction = float(cfg.get("preserve_rare_fraction", 0.5))
    max_remove_fraction = float(cfg.get("max_remove_fraction_of_rare", 0.35))
    max_remove_questions = cfg.get("max_remove_questions")
    max_remove_questions = None if max_remove_questions in (None, "null", "none") else int(max_remove_questions)
    max_remove_interaction_fraction = float(cfg.get("max_remove_interaction_fraction", 0.03))

    rare_ids = {qid for qid, row in stats.items() if row["count"] < min_count}
    candidates = []
    for qid in rare_ids:
        row = stats[qid]
        acc = row["accuracy"]
        if acc_low <= acc <= acc_high:
            rarity = max(0.0, (min_count - row["count"]) / max(min_count, 1))
            score = row["entropy"] * (1.0 + rarity)
            candidates.append((score, qid, row))

    if not candidates:
        return set(), {
            "enabled": True,
            "min_train_count": min_count,
            "rare_questions": len(rare_ids),
            "candidate_questions": 0,
            "removed_questions": 0,
        }

    rare_budget = int(len(rare_ids) * max(0.0, min(1.0, 1.0 - preserve_rare_fraction)))
    fraction_budget = int(len(rare_ids) * max(0.0, min(1.0, max_remove_fraction)))
    remove_budget = min(rare_budget, fraction_budget, len(candidates))
    if max_remove_questions is not None:
        remove_budget = min(remove_budget, max_remove_questions)

    total_train_interactions = sum(int(row["count"]) for row in stats.values())
    interaction_budget = int(total_train_interactions * max(0.0, max_remove_interaction_fraction))
    candidates.sort(key=lambda x: (x[0], -x[2]["count"]), reverse=True)
    removed: set[str] = set()
    removed_interactions = 0
    for _, qid, row in candidates:
        if len(removed) >= remove_budget:
            break
        if interaction_budget > 0 and removed_interactions + int(row["count"]) > interaction_budget:
            continue
        removed.add(qid)
        removed_interactions += int(row["count"])

    return removed, {
        "enabled": True,
        "min_train_count": min_count,
        "unstable_acc_low": acc_low,
        "unstable_acc_high": acc_high,
        "rare_questions": len(rare_ids),
        "candidate_questions": len(candidates),
        "removed_questions": len(removed),
        "removed_train_interactions": removed_interactions,
        "preserve_rare_fraction": preserve_rare_fraction,
        "max_remove_fraction_of_rare": max_remove_fraction,
        "max_remove_interaction_fraction": max_remove_interaction_fraction,
    }


def _select_min_train_count_questions(
    train_rows: List[Dict[str, Any]],
    min_train_count: int,
) -> tuple[set[str], Dict[str, Any]]:
    if min_train_count <= 0:
        return set(), {"enabled": False}
    stats = _question_stats(train_rows)
    removed = {qid for qid, row in stats.items() if int(row["count"]) < min_train_count}
    return removed, {
        "enabled": True,
        "min_train_count": min_train_count,
        "removed_questions": len(removed),
        "removed_train_interactions": int(sum(stats[qid]["count"] for qid in removed)),
        "kept_questions": len(stats) - len(removed),
    }


def _drop_questions_from_splits(
    split_rows: Dict[str, List[Dict[str, Any]]],
    question_ids: set[str],
    min_len: int,
) -> tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    if not question_ids:
        return split_rows, {"removed_questions": 0, "removed_interactions_by_split": {}}
    cleaned: Dict[str, List[Dict[str, Any]]] = {}
    removed_by_split: Dict[str, int] = {}
    dropped_sequences_by_split: Dict[str, int] = {}
    for split, rows in split_rows.items():
        out = []
        removed = 0
        dropped = 0
        for seq in rows:
            interactions = []
            for it in seq.get("interactions", []):
                if str(it.get("question_id")) in question_ids:
                    removed += 1
                    continue
                interactions.append(it)
            if len(interactions) < min_len:
                dropped += 1
                continue
            row = dict(seq)
            row["interactions"] = interactions
            out.append(row)
        cleaned[split] = out
        removed_by_split[split] = removed
        dropped_sequences_by_split[split] = dropped
    return cleaned, {
        "removed_questions": len(question_ids),
        "removed_interactions_by_split": removed_by_split,
        "dropped_sequences_by_split": dropped_sequences_by_split,
    }


def _student_sample(
    rows: List[Dict[str, Any]],
    sample_students: int | None,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    if not sample_students or sample_students <= 0 or len(rows) <= sample_students:
        return rows
    selected = set(rng.sample([str(row["student_id"]) for row in rows], sample_students))
    return [row for row in rows if str(row["student_id"]) in selected]


def _student_sample_splits(
    split_rows: Dict[str, List[Dict[str, Any]]],
    sample_students: int | None,
    rng: random.Random,
) -> Dict[str, List[Dict[str, Any]]]:
    if not sample_students or sample_students <= 0:
        return split_rows
    all_student_ids = sorted({str(row["student_id"]) for rows in split_rows.values() for row in rows})
    if len(all_student_ids) <= sample_students:
        return split_rows
    selected = set(rng.sample(all_student_ids, sample_students))
    return {
        split: [row for row in rows if str(row["student_id"]) in selected]
        for split, rows in split_rows.items()
    }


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


def _segment_provided_sequence(seq: Dict[str, Any], max_len: int, min_len: int) -> List[Dict[str, Any]]:
    interactions = seq["interactions"]
    num = len(interactions)
    if num < min_len:
        return []
    if num <= max_len:
        return [seq]

    segment = num // max_len
    start = num - segment * max_len
    chunks: List[Dict[str, Any]] = []
    raw_sid = str(seq["student_id"])

    def make_chunk(chunk_idx: int, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        sid = f"{raw_sid}_seg{chunk_idx}"
        chunk_rows = []
        for local_t, it in enumerate(rows):
            row = dict(it)
            row["student_id"] = sid
            row["timestamp"] = local_t
            chunk_rows.append(row)
        return {"student_id": sid, "interactions": chunk_rows, "source": seq.get("source", "real")}

    chunk_idx = 0
    if start > 0:
        # Keep the prefix segment so provided train/test splits retain their original coverage.
        chunks.append(make_chunk(chunk_idx, interactions[:start]))
        chunk_idx += 1
    tail = interactions[start:]
    for i in range(segment):
        chunks.append(make_chunk(chunk_idx, tail[i * max_len:(i + 1) * max_len]))
        chunk_idx += 1
    return chunks


def _drop_eval_questions_unseen_in_train(
    rows: List[Dict[str, Any]],
    train_question_ids: set[str],
    min_len: int,
) -> List[Dict[str, Any]]:
    out = []
    for seq in rows:
        interactions = [
            it for it in seq.get("interactions", [])
            if str(it.get("question_id")) in train_question_ids
        ]
        if len(interactions) < min_len:
            continue
        row = dict(seq)
        row["interactions"] = interactions
        out.append(row)
    return out


def preprocess(cfg: Dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    cleaning_cfg = dataset.get("data_cleaning", {})
    raw_dir = Path(dataset["raw_dir"])
    processed_dir = ensure_dir(dataset["processed_dir"])
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    split_sequences: Dict[str, List[Dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    split_mode = str(dataset.get("split_mode", "configured")).lower()
    prefer_inter_file = bool(dataset.get("prefer_inter_file", False))
    has_sequence_splits = any(dataset.get(f"{split}_sequence_file") for split in ("train", "valid", "test"))
    inter_file = dataset.get("inter_file")
    reference_style_file = dataset.get("reference_style_file", dataset.get("mikt_style_file"))
    q2c: Dict[str, List[str]] = {}
    if not reference_style_file:
        q2c_file = dataset.get("q2c_file")
        q2c_path = dataset.get("q2c_path")
        if q2c_path:
            q2c = _read_q2c(Path(q2c_path))
        elif q2c_file:
            q2c = _read_q2c(raw_dir / str(q2c_file))
    use_inter_file = bool(inter_file and (prefer_inter_file or not has_sequence_splits))
    if reference_style_file:
        rows, inferred_q2c = _read_reference_style_csv(raw_dir / str(reference_style_file), dataset, "real")
        split_sequences["train"].extend(rows)
        q2c = inferred_q2c
        has_sequence_splits = False
    elif use_inter_file:
        split_sequences["train"].extend(_read_inter_csv(raw_dir / inter_file, q2c, "real"))
        has_sequence_splits = False
    else:
        for split in ("train", "valid", "test"):
            seq_file = dataset.get(f"{split}_sequence_file")
            if seq_file:
                split_sequences[split].extend(_read_three_line_sequences(raw_dir / seq_file, q2c, "real"))
    if not any(split_sequences.values()):
        raise FileNotFoundError(f"No supported KT files found for dataset {dataset['name']} in {raw_dir}")

    excluded_question_ids = _read_excluded_question_ids(dataset, raw_dir)
    question_texts = {}
    if dataset.get("questions_file"):
        question_texts = _read_question_texts(raw_dir / dataset["questions_file"])
    image_map = _index_images(Path(dataset.get("image_dir", ""))) if dataset.get("image_dir") else {}

    seed = int(cfg.get("training", {}).get("seed", dataset.get("seed", 42)))
    set_seed(seed)
    rng = random.Random(seed)
    min_len = int(dataset.get("min_seq_len", 3))
    max_len = int(dataset.get("max_seq_len", 200))
    valid_ratio = float(dataset.get("valid_ratio", 0.0))
    drop_missing_concepts = bool(dataset.get("drop_missing_concepts", False))
    min_interactions_per_student = int(dataset.get("min_interactions_per_student", 0))
    sample_students = dataset.get("sample_students")
    sample_students = None if sample_students in (None, "null", "none", 0) else int(sample_students)

    cleaning_report: Dict[str, Any] = {
        "drop_missing_concepts": drop_missing_concepts,
        "excluded_question_count": len(excluded_question_ids),
        "deduplicate_records": bool(cleaning_cfg.get("deduplicate_records", False)),
        "deduplicated_interactions": 0,
        "pre_split_removed_interactions_by_split": {},
        "pre_split_removed_sequences_by_split": {},
    }
    for split, rows in list(split_sequences.items()):
        filtered = []
        removed_interactions = 0
        removed_sequences = 0
        for seq in rows:
            before_dedup = len(seq.get("interactions", []))
            seq, dedup_removed = _deduplicate_sequence(seq, cleaning_cfg)
            cleaning_report["deduplicated_interactions"] += dedup_removed
            seq = _filter_sequence(seq, drop_missing_concepts, excluded_question_ids)
            removed_interactions += before_dedup - len(seq["interactions"])
            if len(seq["interactions"]) < max(min_len, min_interactions_per_student):
                removed_sequences += 1
                continue
            filtered.append(seq)
        split_sequences[split] = filtered
        cleaning_report["pre_split_removed_interactions_by_split"][split] = removed_interactions
        cleaning_report["pre_split_removed_sequences_by_split"][split] = removed_sequences
    if not any(split_sequences.values()):
        raise ValueError(f"All sequences filtered out by min_seq_len={min_len}")

    use_existing_train_test = split_mode in {"existing_train_test", "provided_train_test"}
    if use_existing_train_test:
        if not split_sequences["train"] or not split_sequences["test"]:
            raise ValueError("existing_train_test split requires dataset.train_sequence_file and dataset.test_sequence_file")
        if sample_students:
            split_sequences = _student_sample_splits(split_sequences, sample_students, rng)
        if bool(dataset.get("filter_eval_unseen_questions", True)):
            train_qids = {
                str(it["question_id"])
                for seq in split_sequences["train"]
                for it in seq.get("interactions", [])
            }
            split_sequences["test"] = _drop_eval_questions_unseen_in_train(split_sequences["test"], train_qids, min_len)
            if split_sequences["valid"]:
                split_sequences["valid"] = _drop_eval_questions_unseen_in_train(split_sequences["valid"], train_qids, min_len)
        has_sequence_splits = True
    elif split_mode in {"paper_user_prefix", "user_prefix_8_2"}:
        pool = split_sequences["train"] + split_sequences["valid"] + split_sequences["test"]
        pool = _student_sample(pool, sample_students, rng)
        train_rows: List[Dict[str, Any]] = []
        test_rows: List[Dict[str, Any]] = []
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
            test_rows.append({
                "student_id": f"{sid}_test",
                "interactions": interactions[split_at:],
                "source": seq.get("source", "real"),
            })
        if not train_rows or not test_rows:
            raise ValueError("paper_user_prefix split produced empty train or test rows")
        split_sequences = {
            "train": train_rows,
            "valid": [],
            "test": test_rows,
        }
        has_sequence_splits = False
    elif split_mode in {"paper_8_2", "random_8_2", "reference_user_random", "mikt_user_random"}:
        pool = split_sequences["train"] + split_sequences["valid"] + split_sequences["test"]
        pool = _student_sample(pool, sample_students, rng)
        rng.shuffle(pool)
        n = len(pool)
        if n < 2:
            raise ValueError(f"Need at least two students after filtering for paper_8_2 split, got {n}")
        n_train = max(1, int(n * float(dataset.get("train_ratio", 0.8))))
        split_sequences = {
            "train": pool[:n_train],
            "valid": [],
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
        n_valid = max(1, int(n * valid_ratio)) if n >= 3 and valid_ratio > 0.0 else 0
        split_sequences = {
            "train": train_pool[:n_train],
            "valid": train_pool[n_train:n_train + n_valid],
            "test": train_pool[n_train + n_valid:],
        }
    elif split_sequences["train"] and not split_sequences["valid"] and valid_ratio > 0.0:
        train_pool = list(split_sequences["train"])
        train_pool = _student_sample(train_pool, sample_students, rng)
        rng.shuffle(train_pool)
        n_valid = max(1, int(len(train_pool) * valid_ratio)) if len(train_pool) >= 3 else 0
        split_sequences["valid"] = train_pool[:n_valid]
        split_sequences["train"] = train_pool[n_valid:] or train_pool[:1]

    lowfreq_drop_ids, lowfreq_report = _select_low_frequency_unstable_questions(
        split_sequences["train"], cleaning_cfg
    )
    split_sequences, post_clean_report = _drop_questions_from_splits(
        split_sequences, lowfreq_drop_ids, min_len
    )
    cleaning_report["low_frequency_unstable_questions"] = lowfreq_report
    cleaning_report["post_split_question_filter"] = post_clean_report
    min_train_count = int(dataset.get("min_train_question_count", 0) or 0)
    min_count_drop_ids, min_count_report = _select_min_train_count_questions(
        split_sequences["train"], min_train_count
    )
    split_sequences, min_count_filter_report = _drop_questions_from_splits(
        split_sequences, min_count_drop_ids, min_len
    )
    cleaning_report["min_train_question_count"] = min_count_report
    cleaning_report["min_train_question_count_filter"] = min_count_filter_report
    if not split_sequences["train"]:
        raise ValueError("All train sequences were filtered out by data_cleaning rules")

    if bool(dataset.get("filter_eval_unseen_questions", True)):
        train_qids = {
            str(it["question_id"])
            for seq in split_sequences["train"]
            for it in seq.get("interactions", [])
        }
        if split_sequences["test"]:
            split_sequences["test"] = _drop_eval_questions_unseen_in_train(split_sequences["test"], train_qids, min_len)
        if split_sequences["valid"]:
            split_sequences["valid"] = _drop_eval_questions_unseen_in_train(split_sequences["valid"], train_qids, min_len)

    for split, rows in list(split_sequences.items()):
        chunked = []
        for seq in rows:
            if use_existing_train_test:
                chunked.extend(_segment_provided_sequence(seq, max_len, min_len))
            else:
                chunked.extend(_chunk_sequence(seq, max_len, min_len))
        split_sequences[split] = chunked
    splits = split_sequences
    if not splits["test"]:
        splits["test"] = splits["train"][:1]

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
        split_path = processed_dir / f"{name}.jsonl"
        if name == "valid" and not rows:
            if split_path.exists():
                split_path.unlink()
            continue
        _write_jsonl(split_path, rows)
    _write_jsonl(processed_dir / "sequences.jsonl", sequences)
    _write_jsonl(processed_dir / "interactions.jsonl", flat)
    _write_jsonl(processed_dir / "train_interactions.jsonl", train_flat)
    with (processed_dir / "questions.json").open("w", encoding="utf-8") as f:
        json.dump(list(questions.values()), f, ensure_ascii=False, indent=2)
    with (processed_dir / "q2c.json").open("w", encoding="utf-8") as f:
        json.dump(q2c, f, ensure_ascii=False, indent=2)
    with (processed_dir / "data_cleaning_report.json").open("w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, ensure_ascii=False, indent=2)
    graph_dir = processed_dir / "graphs"
    for stale_name in ("graph_real.pt", "graph_syn.pt", "node2idx.json"):
        stale_path = graph_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()


def main() -> None:
    args = parse_config_arg("Preprocess KT data for L-HAKT")
    preprocess(load_config(args.config))


if __name__ == "__main__":
    main()
