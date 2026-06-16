from typing import Dict, Optional

import torch
import torch.nn.functional as F


def masked_bce_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if logits.shape != labels.shape or logits.shape != mask.shape:
        raise ValueError(f"Shape mismatch: logits={logits.shape}, labels={labels.shape}, mask={mask.shape}")
    loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    mask_f = mask.float()
    if weight is not None:
        if weight.shape != logits.shape:
            raise ValueError(f"Weight shape mismatch: weight={weight.shape}, logits={logits.shape}")
        mask_f = mask_f * weight.float()
    denom = mask_f.sum().clamp_min(1.0)
    return (loss * mask_f).sum() / denom


def graph_alignment_loss(
    real_tangent: torch.Tensor,
    syn_tangent: Optional[torch.Tensor],
    temperature: float,
    max_nodes: Optional[int] = None,
) -> torch.Tensor:
    if syn_tangent is None:
        return real_tangent.new_tensor(0.0)
    n = min(real_tangent.size(0), syn_tangent.size(0))
    if n == 0:
        return real_tangent.new_tensor(0.0)
    if max_nodes is not None and n > int(max_nodes):
        if int(max_nodes) <= 0:
            raise ValueError(f"contrastive max_nodes must be positive, got {max_nodes}")
        perm = torch.randperm(n, device=real_tangent.device)[: int(max_nodes)]
        real_tangent = real_tangent.index_select(0, perm)
        syn_tangent = syn_tangent.index_select(0, perm)
        n = int(max_nodes)
    real = F.normalize(real_tangent[:n], dim=-1)
    syn = F.normalize(syn_tangent[:n], dim=-1)
    logits = real @ syn.t() / max(temperature, 1e-6)
    labels = torch.arange(n, device=real.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def pairwise_ranking_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 0.0,
    max_pairs: int = 4096,
) -> torch.Tensor:
    if logits.shape != labels.shape or logits.shape != mask.shape:
        raise ValueError(f"Shape mismatch: logits={logits.shape}, labels={labels.shape}, mask={mask.shape}")
    valid_logits = logits[mask]
    valid_labels = labels[mask].float()
    pos = valid_logits[valid_labels > 0.5]
    neg = valid_logits[valid_labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_tensor(0.0)
    max_pairs = int(max_pairs)
    if max_pairs <= 0:
        raise ValueError(f"rank max_pairs must be positive, got {max_pairs}")
    pair_count = min(max_pairs, pos.numel() * neg.numel())
    pos_idx = torch.randint(pos.numel(), (pair_count,), device=logits.device)
    neg_idx = torch.randint(neg.numel(), (pair_count,), device=logits.device)
    diff = pos[pos_idx] - neg[neg_idx] - float(margin)
    return F.softplus(-diff).mean()


def total_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    alpha: float,
    syn_q_emb: Optional[torch.Tensor],
    temperature: float,
    contrastive_max_nodes: Optional[int] = None,
    pred_weight: Optional[torch.Tensor] = None,
    alpha_rank: float = 0.0,
    rank_margin: float = 0.0,
    rank_max_pairs: int = 4096,
) -> torch.Tensor:
    pred = masked_bce_with_logits(outputs["logits"], labels, outputs["mask"], pred_weight)
    align_source = outputs.get("graph_emb", outputs["q_emb"])
    align = graph_alignment_loss(align_source, syn_q_emb, temperature, contrastive_max_nodes)
    rank = pairwise_ranking_loss(outputs["logits"], labels, outputs["mask"], rank_margin, rank_max_pairs)
    return pred + alpha * align + float(alpha_rank) * rank
