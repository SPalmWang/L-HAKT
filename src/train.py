import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import ConcatDataset, DataLoader

from src.config import dump_yaml, ensure_dir, load_config, parse_config_arg, set_seed
from src.data.collate import kt_collate
from src.data.dataset_base import LHAKTDataset
from src.data.features import question_concept_features, question_level_features, question_multi_concept_features, train_concept_stats, train_question_stats
from src.evaluate import _edge_type_metadata, _graph_metadata, evaluate_model
from src.graph.build_graph import build_and_save_graphs
from src.losses import total_loss
from src.models.lhakt import LHAKT


def _setup_logger(out_dir: Path) -> logging.Logger:
    ensure_dir(out_dir)
    logger = logging.getLogger("lhakt")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(out_dir / "training.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _make_loaders(
    cfg: Dict,
    qid_to_idx: Dict[str, int],
    qid_to_concept_idx: Dict[str, int] | None = None,
    question_multi_concept_idx: torch.Tensor | None = None,
) -> Tuple[DataLoader, DataLoader]:
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    max_seq_len = int(cfg["dataset"].get("max_seq_len", 200))
    batch_size = int(cfg["training"]["batch_size"])
    tr = cfg["training"]
    precompute_history = bool(tr.get("precompute_history_features", tr.get("use_history_features", False)))
    precompute_skill_state = bool(tr.get("precompute_skill_state_features", tr.get("use_lightweight_skill_state", False)))
    use_existing_split_loader = str(cfg["dataset"].get("split_mode", "")).lower() in {
        "existing_train_test",
        "provided_train_test",
    }
    dataset_kwargs = {
        "qid_to_concept_idx": qid_to_concept_idx,
        "question_multi_concept_idx": question_multi_concept_idx,
        "precompute_history_features": precompute_history,
        "history_feature_mode": str(tr.get("history_feature_mode", "basic")),
        "precompute_skill_state_features": precompute_skill_state,
        "include_first_interaction": use_existing_split_loader,
        "pad_to_len": max_seq_len - 1 if use_existing_split_loader else None,
        "pad_side": "left" if use_existing_split_loader else "right",
    }
    train_dataset_kwargs = dict(dataset_kwargs)
    train_dataset_kwargs.update({
        "random_crop": bool(tr.get("random_train_crop", False)),
        "random_crop_min_len": int(tr.get("random_crop_min_len", 20)),
        "random_crop_prob": float(tr.get("random_crop_prob", 1.0)),
    })
    train_ds = LHAKTDataset(processed_dir / "train.jsonl", qid_to_idx, max_seq_len, **train_dataset_kwargs, source_id=0)
    if bool(cfg["training"].get("use_synthetic_train", False)):
        syn_path_cfg = cfg["training"].get("synthetic_train_path")
        syn_path = Path(syn_path_cfg) if syn_path_cfg else processed_dir / "synthetic" / "synthetic_sequences.jsonl"
        if not syn_path.exists():
            raise FileNotFoundError(f"training.use_synthetic_train=true but missing {syn_path}")
        train_ds = ConcatDataset([
            train_ds,
            LHAKTDataset(syn_path, qid_to_idx, max_seq_len, **train_dataset_kwargs, source_id=1),
        ])
    test_ds = LHAKTDataset(processed_dir / "test.jsonl", qid_to_idx, max_seq_len, **dataset_kwargs, source_id=0)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=kt_collate),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=kt_collate),
    )


def _edge_types_to_idx(graph: Dict, edge_type_to_idx: Dict[str, int]) -> torch.Tensor:
    raw_types = graph.get("edge_types")
    edge_count = int(graph["edge_index"].size(1))
    if raw_types is None:
        raw_types = ["default"] * edge_count
    if len(raw_types) != edge_count:
        raise ValueError(f"edge_types length mismatch: {len(raw_types)} != {edge_count}")
    missing = sorted(set(raw_types) - set(edge_type_to_idx))
    if missing:
        raise ValueError(f"Synthetic graph contains unseen edge types: {missing}")
    return torch.tensor([edge_type_to_idx[edge_type] for edge_type in raw_types], dtype=torch.long)


def _count_sequence_distribution(
    path: Path,
    qid_to_idx: Dict[str, int],
    qid_to_concept_idx: Dict[str, int],
) -> tuple[Counter, Counter]:
    question_counts: Counter = Counter()
    concept_counts: Counter = Counter()
    if not path.exists():
        return question_counts, concept_counts
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                seq = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {exc}") from exc
            for it in seq.get("interactions", []):
                qid = str(it.get("question_id"))
                q_idx = qid_to_idx.get(qid)
                if q_idx is None:
                    continue
                question_counts[q_idx] += 1
                c_idx = qid_to_concept_idx.get(qid, 0)
                if c_idx > 0:
                    concept_counts[c_idx] += 1
    return question_counts, concept_counts


def _synthetic_quality_weights(
    cfg: Dict,
    qid_to_idx: Dict[str, int],
    qid_to_concept_idx: Dict[str, int],
    num_concepts: int,
) -> torch.Tensor | None:
    tr = cfg["training"]
    if not bool(tr.get("use_synthetic_quality_weight", False)):
        return None
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    syn_path_cfg = tr.get("synthetic_train_path")
    syn_path = Path(syn_path_cfg) if syn_path_cfg else processed_dir / "synthetic" / "synthetic_sequences.jsonl"
    real_q, real_c = _count_sequence_distribution(processed_dir / "train.jsonl", qid_to_idx, qid_to_concept_idx)
    syn_q, syn_c = _count_sequence_distribution(syn_path, qid_to_idx, qid_to_concept_idx)
    if not syn_q:
        return None

    num_questions = len(qid_to_idx)
    q_smoothing = float(tr.get("quality_smoothing", 1.0))
    beta = float(tr.get("quality_beta", 0.5))
    min_w = float(tr.get("quality_min_weight", 0.25))
    max_w = float(tr.get("quality_max_weight", 2.0))

    real_q_total = float(sum(real_q.values()))
    syn_q_total = float(sum(syn_q.values()))
    real_c_total = float(sum(real_c.values()))
    syn_c_total = float(sum(syn_c.values()))

    weights = torch.ones(num_questions, dtype=torch.float32)
    concept_slots = max(int(num_concepts), 0) + 1
    idx_to_concept = {q_idx: qid_to_concept_idx.get(qid, 0) for qid, q_idx in qid_to_idx.items()}
    for q_idx in range(num_questions):
        real_q_prob = (float(real_q.get(q_idx, 0)) + q_smoothing) / (real_q_total + q_smoothing * num_questions)
        syn_q_prob = (float(syn_q.get(q_idx, 0)) + q_smoothing) / (syn_q_total + q_smoothing * num_questions)
        q_ratio = (real_q_prob / max(syn_q_prob, 1e-12)) ** beta

        c_idx = int(idx_to_concept.get(q_idx, 0))
        if c_idx > 0:
            real_c_prob = (float(real_c.get(c_idx, 0)) + q_smoothing) / (real_c_total + q_smoothing * concept_slots)
            syn_c_prob = (float(syn_c.get(c_idx, 0)) + q_smoothing) / (syn_c_total + q_smoothing * concept_slots)
            c_ratio = (real_c_prob / max(syn_c_prob, 1e-12)) ** beta
            weight = (q_ratio * c_ratio) ** 0.5
        else:
            weight = q_ratio
        weights[q_idx] = float(min(max(weight, min_w), max_w))

    syn_weight_sum = sum(float(weights[q_idx]) * count for q_idx, count in syn_q.items())
    syn_count = float(sum(syn_q.values()))
    if syn_count > 0 and syn_weight_sum > 0:
        weights = weights / (syn_weight_sum / syn_count)
    return weights.clamp(min_w, max_w)


def train(cfg: Dict) -> Dict[str, float]:
    tr = cfg["training"]
    if bool(tr.get("enforce_paper_components", False)):
        if not bool(tr.get("use_synthetic_train", False)):
            raise ValueError("training.enforce_paper_components=true requires use_synthetic_train=true")
        if float(tr.get("alpha_contrastive", 0.0)) <= 0.0:
            raise ValueError("training.enforce_paper_components=true requires alpha_contrastive > 0")
        if not bool(tr.get("use_hgru_output", True)):
            raise ValueError("training.enforce_paper_components=true requires use_hgru_output=true")
    set_seed(int(tr["seed"]))
    requested_device = str(tr.get("device", "cpu"))
    device = torch.device(requested_device if requested_device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    out_dir = ensure_dir(cfg.get("output", {}).get("dir", f"outputs/{cfg['dataset']['name']}"))
    logger = _setup_logger(out_dir)
    dump_yaml(cfg, out_dir / "config.yaml")

    graph_dir = processed_dir / "graphs"
    if not (graph_dir / "graph_real.pt").exists():
        build_and_save_graphs(cfg)
    graph = torch.load(graph_dir / "graph_real.pt", map_location="cpu")
    syn_graph = torch.load(graph_dir / "graph_syn.pt", map_location="cpu") if (graph_dir / "graph_syn.pt").exists() else None
    if bool(tr.get("enforce_paper_components", False)) and syn_graph is None:
        raise FileNotFoundError("training.enforce_paper_components=true requires processed graph_syn.pt")
    qid_to_idx, question_node_idx = _graph_metadata(graph)
    edge_type_to_idx, edge_type_idx = _edge_type_metadata(graph)
    concept_to_idx, question_concept_idx, qid_to_concept_idx = question_concept_features(processed_dir, qid_to_idx)
    question_multi_concept_idx = question_multi_concept_features(processed_dir, qid_to_idx, concept_to_idx)
    question_level_idx = question_level_features(processed_dir, qid_to_idx)
    question_stats = train_question_stats(processed_dir, qid_to_idx)
    concept_stats = train_concept_stats(processed_dir, qid_to_concept_idx, len(concept_to_idx))
    synthetic_quality = _synthetic_quality_weights(cfg, qid_to_idx, qid_to_concept_idx, len(concept_to_idx))
    if synthetic_quality is not None:
        synthetic_quality = synthetic_quality.to(device)
    train_loader, test_loader = _make_loaders(cfg, qid_to_idx, qid_to_concept_idx, question_multi_concept_idx)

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]), weight_decay=float(tr.get("weight_decay", 0.0)))
    syn_edge = syn_graph["edge_index"].to(device) if syn_graph else None
    syn_edge_type = _edge_types_to_idx(syn_graph, edge_type_to_idx).to(device) if syn_graph else None
    best_auc = -1.0
    best_metrics: Dict[str, float] = {}
    best_epoch = -1

    for epoch in range(int(tr["epochs"])):
        model.train()
        losses = []
        max_train_batches = tr.get("max_train_batches")
        for batch_idx, batch in enumerate(train_loader):
            if max_train_batches is not None and batch_idx >= int(max_train_batches):
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            syn_q_emb = None
            if syn_edge is not None:
                syn_q_emb = model.graph_tangent(syn_edge, syn_edge_type)
            pred_weight = None
            synthetic_loss_weight = float(tr.get("synthetic_loss_weight", 1.0))
            if "source_id" in batch and (synthetic_loss_weight != 1.0 or synthetic_quality is not None):
                syn_weight = torch.full_like(batch["target_correct"], synthetic_loss_weight)
                if synthetic_quality is not None:
                    syn_weight = syn_weight * synthetic_quality[batch["target_q"].long()]
                pred_weight = torch.where(
                    batch["source_id"].long().eq(1),
                    syn_weight,
                    torch.ones_like(batch["target_correct"]),
                )
            loss = total_loss(
                outputs,
                batch["target_correct"],
                float(tr.get("alpha_contrastive", 0.0)),
                syn_q_emb,
                float(tr.get("contrastive_temperature", 0.2)),
                tr.get("contrastive_max_nodes"),
                pred_weight,
                float(tr.get("alpha_rank", 0.0)),
                float(tr.get("rank_margin", 0.0)),
                int(tr.get("rank_max_pairs", 4096)),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}: {loss}")
            loss.backward()
            grad_clip = tr.get("grad_clip")
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            losses.append(float(loss.item()))
        test_metrics = evaluate_model(model, test_loader, device)
        logger.info(
            "epoch=%s train_loss=%.6f test_loss=%.6f test_acc=%.6f test_auc=%.6f",
            epoch,
            sum(losses) / max(len(losses), 1),
            test_metrics["loss"],
            test_metrics["acc"],
            test_metrics["auc"],
        )
        torch.save({"model": model.state_dict(), "epoch": epoch, "test": test_metrics}, out_dir / "last.pt")
        if test_metrics["auc"] > best_auc:
            best_auc = test_metrics["auc"]
            best_epoch = epoch
            best_metrics = test_metrics
            torch.save({"model": model.state_dict(), "epoch": epoch, "test": test_metrics}, out_dir / "best.pt")

    last_ckpt = out_dir / "last.pt"
    state = torch.load(last_ckpt, map_location=device)
    model.load_state_dict(state["model"])
    final_test_metrics = evaluate_model(model, test_loader, device)
    best_ckpt = out_dir / "best.pt"
    best_checkpoint_test_metrics = best_metrics
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(best_state["model"])
        best_checkpoint_test_metrics = evaluate_model(model, test_loader, device)
    metrics = {
        "best_epoch": best_epoch,
        "best_test": best_metrics,
        "best_checkpoint_test": best_checkpoint_test_metrics,
        "final_test": final_test_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "best_checkpoint_test_epoch=%s best_checkpoint_test_acc=%.6f best_checkpoint_test_auc=%.6f",
        best_epoch,
        best_checkpoint_test_metrics["acc"],
        best_checkpoint_test_metrics["auc"],
    )
    logger.info("final_test_acc=%.6f final_test_auc=%.6f", final_test_metrics["acc"], final_test_metrics["auc"])
    return final_test_metrics


def main() -> None:
    args = parse_config_arg("Train L-HAKT")
    train(load_config(args.config))


if __name__ == "__main__":
    main()
