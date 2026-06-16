import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.collate import kt_collate
from src.data.dataset_base import LHAKTDataset
from src.data.features import question_concept_features, question_level_features, question_multi_concept_features, train_concept_stats, train_question_stats
from src.losses import masked_bce_with_logits
from src.models.lhakt import LHAKT


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        wins = sum(float(p > n) + 0.5 * float(p == n) for p in pos for n in neg)
        return float(wins / (len(pos) * len(neg)))


def _graph_metadata(graph: Dict) -> Tuple[Dict[str, int], torch.Tensor]:
    questions = sorted(
        ((key.split(":", 1)[1], idx) for key, idx in graph["node2idx"].items() if key.startswith("question:")),
        key=lambda x: x[1],
    )
    qid_to_idx = {qid: i for i, (qid, _) in enumerate(questions)}
    question_node_idx = torch.tensor([idx for _, idx in questions], dtype=torch.long)
    return qid_to_idx, question_node_idx


def _edge_type_metadata(graph: Dict) -> Tuple[Dict[str, int], torch.Tensor]:
    raw_types = graph.get("edge_types")
    edge_count = int(graph["edge_index"].size(1))
    if raw_types is None:
        raw_types = ["default"] * edge_count
    if len(raw_types) != edge_count:
        raise ValueError(f"edge_types length mismatch: {len(raw_types)} != {edge_count}")
    edge_type_to_idx = {edge_type: idx for idx, edge_type in enumerate(sorted(set(raw_types)))}
    edge_type_idx = torch.tensor([edge_type_to_idx[edge_type] for edge_type in raw_types], dtype=torch.long)
    return edge_type_to_idx, edge_type_idx


def build_model_from_checkpoint(cfg: Dict, checkpoint: str | Path, device: torch.device) -> Tuple[LHAKT, Dict[str, int]]:
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    graph = torch.load(processed_dir / "graphs" / "graph_real.pt", map_location="cpu")
    qid_to_idx, question_node_idx = _graph_metadata(graph)
    edge_type_to_idx, edge_type_idx = _edge_type_metadata(graph)
    concept_to_idx, question_concept_idx, qid_to_concept_idx = question_concept_features(processed_dir, qid_to_idx)
    question_multi_concept_idx = question_multi_concept_features(processed_dir, qid_to_idx, concept_to_idx)
    question_level_idx = question_level_features(processed_dir, qid_to_idx)
    question_stats = train_question_stats(processed_dir, qid_to_idx)
    concept_stats = train_concept_stats(processed_dir, qid_to_concept_idx, len(concept_to_idx))
    tr = cfg["training"]
    model = LHAKT(
        num_questions=len(qid_to_idx),
        graph_num_nodes=len(graph["node2idx"]),
        question_node_idx=question_node_idx,
        edge_index=graph["edge_index"],
        edge_type_idx=edge_type_idx,
        num_edge_types=len(edge_type_to_idx),
        embed_dim=int(tr["embed_dim"]),
        hidden_dim=int(tr["hidden_dim"]),
        graph_layers=int(tr["graph_layers"]),
        dropout=float(tr.get("dropout", 0.0)),
        curvature_init=float(tr.get("curvature_init", 1.0)),
        trainable_curvature=bool(tr.get("trainable_curvature", True)),
        max_seq_len=int(cfg["dataset"].get("max_seq_len", 200)),
        num_concepts=len(concept_to_idx),
        question_concept_idx=question_concept_idx,
        question_multi_concept_idx=question_multi_concept_idx,
        question_level_idx=question_level_idx,
        question_stats=question_stats,
        concept_stats=concept_stats,
        graph_relation_aware=bool(tr.get("graph_relation_aware", True)),
        use_hgru_context=bool(tr.get("use_hgru_context", True)),
        use_hgru_output=bool(tr.get("use_hgru_output", True)),
        use_history_features=bool(tr.get("use_history_features", False)),
        history_feature_mode=str(tr.get("history_feature_mode", "basic")),
        use_aux_gru=bool(tr.get("use_aux_gru", False)),
        use_concept_attention=bool(tr.get("use_concept_attention", False)),
        use_rasch_residual=bool(tr.get("use_rasch_residual", False)),
        rasch_scale_init=float(tr.get("rasch_scale_init", 1.0)),
        init_rasch_difficulty_from_stats=bool(tr.get("init_rasch_difficulty_from_stats", True)),
        use_lightweight_skill_state=bool(tr.get("use_lightweight_skill_state", False)),
        use_target_history_attention=bool(tr.get("use_target_history_attention", False)),
        use_source_embedding=bool(tr.get("use_source_embedding", False)),
        use_dynamic_skill_state=bool(tr.get("use_dynamic_skill_state", False)),
        use_dynamic_rasch_logit=bool(tr.get("use_dynamic_rasch_logit", False)),
        dynamic_rasch_scale=float(tr.get("dynamic_rasch_scale", 5.0)),
        dynamic_logit_mode=str(tr.get("dynamic_logit_mode", "residual")),
        dynamic_use_graph_question=bool(tr.get("dynamic_use_graph_question", True)),
        dynamic_init_difficulty_from_stats=bool(tr.get("dynamic_init_difficulty_from_stats", False)),
        use_start_token_input=bool(tr.get("use_start_token_input", False)),
        prior_scale_init=float(tr.get("prior_scale_init", 0.0)),
        concept_prior_scale_init=float(tr.get("concept_prior_scale_init", 0.0)),
    ).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    model.eval()
    return model, qid_to_idx


@torch.no_grad()
def evaluate_model(model: LHAKT, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    losses = []
    all_labels = []
    all_scores = []
    try:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(batch)
            loss = masked_bce_with_logits(outputs["logits"], batch["target_correct"], outputs["mask"])
            probs = torch.sigmoid(outputs["logits"])
            mask = outputs["mask"]
            losses.append(float(loss.item()))
            all_labels.extend(batch["target_correct"][mask].detach().cpu().numpy().tolist())
            all_scores.extend(probs[mask].detach().cpu().numpy().tolist())
    finally:
        if was_training:
            model.train()
    labels = np.asarray(all_labels, dtype=np.int64)
    scores = np.asarray(all_scores, dtype=np.float64)
    preds = (scores >= 0.5).astype(np.int64)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "acc": float(np.mean(preds == labels)) if labels.size else 0.0,
        "auc": _auc(labels, scores) if labels.size else 0.5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate L-HAKT")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=("train", "test"), help="Dataset split to evaluate.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device(cfg["training"].get("device", "cpu") if torch.cuda.is_available() else "cpu")
    model, qid_to_idx = build_model_from_checkpoint(cfg, args.checkpoint, device)
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    concept_to_idx, _, qid_to_concept_idx = question_concept_features(processed_dir, qid_to_idx)
    question_multi_concept_idx = question_multi_concept_features(processed_dir, qid_to_idx, concept_to_idx)
    tr = cfg["training"]
    use_existing_split_loader = str(cfg["dataset"].get("split_mode", "")).lower() in {
        "existing_train_test",
        "provided_train_test",
    }
    max_seq_len = int(cfg["dataset"].get("max_seq_len", 200))
    dataset = LHAKTDataset(
        processed_dir / f"{args.split}.jsonl",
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
    loader = DataLoader(dataset, batch_size=int(cfg["training"]["batch_size"]), shuffle=False, collate_fn=kt_collate)
    metrics = evaluate_model(model, loader, device)
    out_dir = Path(cfg.get("output", {}).get("dir", processed_dir / "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{args.split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
