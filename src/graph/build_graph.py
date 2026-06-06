import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch

from src.config import ensure_dir, load_config, parse_config_arg


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _add_node(mapping: Dict[str, int], node_type: str, raw_id: str, frozen: bool = False) -> int:
    key = f"{node_type}:{raw_id}"
    if key not in mapping:
        if frozen:
            return -1
        mapping[key] = len(mapping)
    return mapping[key]


def build_graph_from_sequences(
    sequences: Iterable[Dict[str, Any]],
    teacher: Dict[str, Any],
    node2idx: Dict[str, int] | None = None,
    frozen_nodes: bool = False,
) -> Dict[str, Any]:
    node2idx = dict(node2idx or {})
    edges: List[Tuple[int, int]] = []
    edge_set = set()
    edge_types: List[str] = []

    def add_edge(src: int, dst: int, edge_type: str) -> None:
        key = (src, dst, edge_type)
        if src < 0 or dst < 0 or key in edge_set:
            return
        edge_set.add(key)
        edges.append((src, dst))
        edge_types.append(edge_type)

    for seq in sequences:
        for it in seq.get("interactions", []):
            qid = str(it["question_id"])
            q_idx = _add_node(node2idx, "question", qid, frozen_nodes)
            if q_idx < 0:
                continue
            concepts = [str(c) for c in teacher.get("questions", {}).get(qid, {}).get("knowledge_points", [])]
            if not concepts:
                concepts = [str(c) for c in it.get("concept_ids", [])]
            for c in concepts:
                c_idx = _add_node(node2idx, "concept", c, frozen_nodes)
                if c_idx < 0:
                    continue
                add_edge(q_idx, c_idx, "question_concept")
                add_edge(c_idx, q_idx, "concept_question")
    for edge in teacher.get("concept_edges", []):
        src = str(edge["source"])
        tgt = str(edge["target"])
        s_idx = _add_node(node2idx, "concept", src, frozen_nodes)
        t_idx = _add_node(node2idx, "concept", tgt, frozen_nodes)
        if s_idx < 0 or t_idx < 0:
            continue
        add_edge(s_idx, t_idx, edge.get("type", "concept_dependency"))
    for meta in teacher.get("questions", {}).values():
        for rel in meta.get("hierarchy", []) + meta.get("dependencies", []):
            src = str(rel.get("parent") or rel.get("source") or "")
            tgt = str(rel.get("child") or rel.get("target") or "")
            if src and tgt:
                s_idx = _add_node(node2idx, "concept", src, frozen_nodes)
                t_idx = _add_node(node2idx, "concept", tgt, frozen_nodes)
                if s_idx >= 0 and t_idx >= 0:
                    add_edge(s_idx, t_idx, "llm_dependency")
    if not edges:
        raise ValueError("Graph construction produced no edges")
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return {"node2idx": node2idx, "edge_index": edge_index, "edge_types": edge_types}


def build_and_save_graphs(cfg: Dict[str, Any]) -> None:
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    teacher_path = processed_dir / "teacher" / "teacher_artifacts.json"
    if not teacher_path.exists():
        raise FileNotFoundError(f"Teacher artifacts not found: {teacher_path}")
    teacher = json.loads(teacher_path.read_text(encoding="utf-8"))
    real = _read_jsonl(processed_dir / "sequences.jsonl")
    syn = _read_jsonl(processed_dir / "synthetic" / "synthetic_sequences.jsonl")
    real_graph = build_graph_from_sequences(real, teacher)
    syn_graph = build_graph_from_sequences(syn or real, teacher, node2idx=real_graph["node2idx"], frozen_nodes=True)
    max_edges = cfg.get("graph", {}).get("max_edges")
    if max_edges:
        seed = int(cfg.get("training", {}).get("seed", 42))
        real_graph = _sample_edges(real_graph, int(max_edges), seed)
        syn_graph = _sample_edges(syn_graph, int(max_edges), seed + 1)
    out_dir = ensure_dir(processed_dir / "graphs")
    torch.save(real_graph, out_dir / "graph_real.pt")
    torch.save(syn_graph, out_dir / "graph_syn.pt")
    with (out_dir / "node2idx.json").open("w", encoding="utf-8") as f:
        json.dump(real_graph["node2idx"], f, ensure_ascii=False, indent=2)


def _sample_edges(graph: Dict[str, Any], max_edges: int, seed: int) -> Dict[str, Any]:
    edge_index = graph["edge_index"]
    if edge_index.size(1) <= max_edges:
        return graph
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(edge_index.size(1)), max_edges))
    graph = dict(graph)
    graph["edge_index"] = edge_index[:, keep].contiguous()
    graph["edge_types"] = [graph["edge_types"][i] for i in keep]
    return graph


def main() -> None:
    args = parse_config_arg("Build real and synthetic L-HAKT graphs")
    build_and_save_graphs(load_config(args.config))


if __name__ == "__main__":
    main()
