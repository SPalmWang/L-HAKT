import json
import logging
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
) -> Tuple[DataLoader, DataLoader, str]:
    processed_dir = Path(cfg["dataset"]["processed_dir"])
    max_seq_len = int(cfg["dataset"].get("max_seq_len", 200))
    batch_size = int(cfg["training"]["batch_size"])
    eval_split = str(cfg["training"].get("eval_split", "test"))
    if eval_split not in {"valid", "test"}:
        raise ValueError(f"training.eval_split must be 'valid' or 'test', got {eval_split}")
    train_ds = LHAKTDataset(processed_dir / "train.jsonl", qid_to_idx, max_seq_len, qid_to_concept_idx)
    if bool(cfg["training"].get("use_synthetic_train", False)):
        syn_path_cfg = cfg["training"].get("synthetic_train_path")
        syn_path = Path(syn_path_cfg) if syn_path_cfg else processed_dir / "synthetic" / "synthetic_sequences.jsonl"
        if not syn_path.exists():
            raise FileNotFoundError(f"training.use_synthetic_train=true but missing {syn_path}")
        train_ds = ConcatDataset([train_ds, LHAKTDataset(syn_path, qid_to_idx, max_seq_len, qid_to_concept_idx)])
    eval_ds = LHAKTDataset(processed_dir / f"{eval_split}.jsonl", qid_to_idx, max_seq_len, qid_to_concept_idx)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=kt_collate),
        DataLoader(eval_ds, batch_size=batch_size, shuffle=False, collate_fn=kt_collate),
        eval_split,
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


def train(cfg: Dict) -> Dict[str, float]:
    tr = cfg["training"]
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
    qid_to_idx, question_node_idx = _graph_metadata(graph)
    edge_type_to_idx, edge_type_idx = _edge_type_metadata(graph)
    concept_to_idx, question_concept_idx, qid_to_concept_idx = question_concept_features(processed_dir, qid_to_idx)
    question_multi_concept_idx = question_multi_concept_features(processed_dir, qid_to_idx, concept_to_idx)
    question_level_idx = question_level_features(processed_dir, qid_to_idx)
    question_stats = train_question_stats(processed_dir, qid_to_idx)
    concept_stats = train_concept_stats(processed_dir, qid_to_concept_idx, len(concept_to_idx))
    loaders = _make_loaders(cfg, qid_to_idx, qid_to_concept_idx)
    train_loader, eval_loader, eval_split = loaders
    metric_prefix = "test" if eval_split == "test" else "valid"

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
        use_aux_gru=bool(tr.get("use_aux_gru", False)),
        prior_scale_init=float(tr.get("prior_scale_init", 0.0)),
        concept_prior_scale_init=float(tr.get("concept_prior_scale_init", 0.0)),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]), weight_decay=float(tr.get("weight_decay", 0.0)))
    syn_edge = syn_graph["edge_index"].to(device) if syn_graph else None
    syn_edge_type = _edge_types_to_idx(syn_graph, edge_type_to_idx).to(device) if syn_graph else None
    best_auc = -1.0
    best_metrics: Dict[str, float] = {}
    no_improve_epochs = 0
    early_stop_patience = tr.get("early_stop_patience")
    early_stop_min_delta = float(tr.get("early_stop_min_delta", 0.0))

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
            loss = total_loss(
                outputs,
                batch["target_correct"],
                float(tr.get("alpha_contrastive", 0.0)),
                syn_q_emb,
                float(tr.get("contrastive_temperature", 0.2)),
                tr.get("contrastive_max_nodes"),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}: {loss}")
            loss.backward()
            grad_clip = tr.get("grad_clip")
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            losses.append(float(loss.item()))
        eval_metrics = evaluate_model(model, eval_loader, device)
        logger.info(
            "epoch=%s train_loss=%.6f %s_loss=%.6f %s_acc=%.6f %s_auc=%.6f",
            epoch,
            sum(losses) / max(len(losses), 1),
            metric_prefix,
            eval_metrics["loss"],
            metric_prefix,
            eval_metrics["acc"],
            metric_prefix,
            eval_metrics["auc"],
        )
        if eval_metrics["auc"] > best_auc + early_stop_min_delta:
            best_auc = eval_metrics["auc"]
            best_metrics = eval_metrics
            no_improve_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, metric_prefix: eval_metrics}, out_dir / "best.pt")
        else:
            no_improve_epochs += 1
        if early_stop_patience is not None and no_improve_epochs >= int(early_stop_patience):
            logger.info(
                "early_stop epoch=%s best_%s_auc=%.6f patience=%s",
                epoch,
                metric_prefix,
                best_auc,
                int(early_stop_patience),
            )
            break

    best_ckpt = out_dir / "best.pt"
    state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(state["model"])
    final_metrics = evaluate_model(model, eval_loader, device)
    metrics = {f"best_{metric_prefix}": best_metrics, f"final_{metric_prefix}": final_metrics}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("final_%s_acc=%.6f final_%s_auc=%.6f", metric_prefix, final_metrics["acc"], metric_prefix, final_metrics["auc"])
    return final_metrics


def main() -> None:
    args = parse_config_arg("Train L-HAKT")
    train(load_config(args.config))


if __name__ == "__main__":
    main()
