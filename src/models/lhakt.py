from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.geometry.hyperbolic import LorentzManifold
from src.models.hgru import HGRU
from src.models.hyperbolic_gnn import HyperbolicGraphEncoder


class LHAKT(nn.Module):
    def __init__(
        self,
        num_questions: int,
        graph_num_nodes: int,
        question_node_idx: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type_idx: Optional[torch.Tensor],
        num_edge_types: int,
        embed_dim: int,
        hidden_dim: int,
        graph_layers: int,
        dropout: float,
        curvature_init: float,
        trainable_curvature: bool,
        num_concepts: int = 0,
        question_concept_idx: Optional[torch.Tensor] = None,
        question_multi_concept_idx: Optional[torch.Tensor] = None,
        question_level_idx: Optional[torch.Tensor] = None,
        question_stats: Optional[torch.Tensor] = None,
        concept_stats: Optional[torch.Tensor] = None,
        graph_relation_aware: bool = True,
        use_hgru_context: bool = True,
        use_hgru_output: bool = True,
        use_history_features: bool = False,
        use_aux_gru: bool = False,
        prior_scale_init: float = 0.0,
        concept_prior_scale_init: float = 0.0,
    ):
        super().__init__()
        self.num_questions = num_questions
        self.register_buffer("question_node_idx", question_node_idx.long())
        self.register_buffer("edge_index", edge_index.long())
        if edge_type_idx is None:
            edge_type_idx = torch.zeros(edge_index.size(1), dtype=torch.long)
        if edge_type_idx.numel() != edge_index.size(1):
            raise ValueError(f"edge_type_idx length mismatch: {edge_type_idx.numel()} != {edge_index.size(1)}")
        self.register_buffer("edge_type_idx", edge_type_idx.long())
        if question_concept_idx is None:
            question_concept_idx = torch.zeros(num_questions, dtype=torch.long)
        if question_multi_concept_idx is None:
            question_multi_concept_idx = question_concept_idx.view(num_questions, 1)
        if question_level_idx is None:
            question_level_idx = torch.ones(num_questions, dtype=torch.long)
        if question_stats is None:
            question_stats = torch.zeros(num_questions, 2, dtype=torch.float32)
        if concept_stats is None:
            concept_stats = torch.zeros(max(int(num_concepts), 0) + 1, 2, dtype=torch.float32)
        if question_concept_idx.numel() != num_questions:
            raise ValueError(f"question_concept_idx length mismatch: {question_concept_idx.numel()} != {num_questions}")
        if question_multi_concept_idx.dim() != 2 or question_multi_concept_idx.size(0) != num_questions:
            raise ValueError(
                f"question_multi_concept_idx shape mismatch: {question_multi_concept_idx.shape}, "
                f"expected ({num_questions}, K)"
            )
        if question_level_idx.numel() != num_questions:
            raise ValueError(f"question_level_idx length mismatch: {question_level_idx.numel()} != {num_questions}")
        if question_stats.shape != (num_questions, 2):
            raise ValueError(f"question_stats shape mismatch: {question_stats.shape} != ({num_questions}, 2)")
        if concept_stats.shape != (max(int(num_concepts), 0) + 1, 2):
            raise ValueError(f"concept_stats shape mismatch: {concept_stats.shape} != ({max(int(num_concepts), 0) + 1}, 2)")
        self.register_buffer("question_concept_idx", question_concept_idx.long())
        self.register_buffer("question_multi_concept_idx", question_multi_concept_idx.long())
        self.register_buffer("question_level_idx", question_level_idx.long().clamp(1, 4))
        self.register_buffer("question_stats", question_stats.float())
        self.register_buffer("concept_stats", concept_stats.float())
        self.use_hgru_context = bool(use_hgru_context)
        self.use_hgru_output = bool(use_hgru_output)
        self.use_history_features = bool(use_history_features)
        self.use_aux_gru = bool(use_aux_gru)
        self.manifold = LorentzManifold(curvature_init, trainable_curvature)
        self.graph_encoder = HyperbolicGraphEncoder(
            graph_num_nodes,
            embed_dim,
            graph_layers,
            self.manifold,
            dropout,
            num_edge_types=max(int(num_edge_types), 1),
            relation_aware=graph_relation_aware,
        )
        self.ans_emb = nn.Embedding(2, embed_dim)
        self.concept_emb = nn.Embedding(max(int(num_concepts), 0) + 1, embed_dim, padding_idx=0)
        self.level_emb = nn.Embedding(5, embed_dim, padding_idx=0)
        self.stat_proj = nn.Linear(2, embed_dim)
        self.concept_stat_proj = nn.Linear(2, embed_dim)
        self.prior_scale = nn.Parameter(torch.tensor(float(prior_scale_init)))
        self.concept_prior_scale = nn.Parameter(torch.tensor(float(concept_prior_scale_init)))
        self.hgru = HGRU(embed_dim, hidden_dim, self.manifold, batch_first=True, context_dim=2 if self.use_hgru_context else 0)
        self.aux_gru = nn.GRU(embed_dim, hidden_dim, batch_first=True) if self.use_aux_gru else None
        self.q_proj = nn.Linear(embed_dim, hidden_dim)
        head_in_dim = hidden_dim + (hidden_dim if self.use_hgru_output else 0) + (hidden_dim if self.use_aux_gru else 0) + (4 if self.use_history_features else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _multi_concept_embedding(self, question_idx: torch.Tensor) -> torch.Tensor:
        concept_idx = self.question_multi_concept_idx[question_idx]
        mask = concept_idx.gt(0).float().unsqueeze(-1)
        emb = self.concept_emb(concept_idx) * mask
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return emb.sum(dim=-2) / denom

    def _multi_concept_stats(self, question_idx: torch.Tensor) -> torch.Tensor:
        concept_idx = self.question_multi_concept_idx[question_idx]
        mask = concept_idx.gt(0).float().unsqueeze(-1)
        stats = self.concept_stats[concept_idx] * mask
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return stats.sum(dim=-2) / denom

    def _history_features(
        self,
        input_correct: torch.Tensor,
        input_concept: torch.Tensor,
        target_concept: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hist_mask = mask.float()
        hist_correct = input_correct.float() * hist_mask
        cum_count = torch.cumsum(hist_mask, dim=1).clamp_min(1.0)
        cum_correct = torch.cumsum(hist_correct, dim=1)
        overall_acc = cum_correct / cum_count
        denom = torch.log(torch.tensor(float(input_correct.size(1) + 1), device=input_correct.device, dtype=overall_acc.dtype))
        overall_seen = torch.log1p(cum_count) / denom
        concept_acc = torch.full_like(overall_acc, 0.5)
        concept_seen = torch.zeros_like(overall_acc)
        for t in range(input_correct.size(1)):
            prev_concepts = input_concept[:, : t + 1]
            prev_correct = hist_correct[:, : t + 1]
            prev_mask = hist_mask[:, : t + 1]
            matched = (prev_concepts == target_concept[:, t].unsqueeze(1)).float() * prev_mask
            count = matched.sum(dim=1)
            correct = (matched * prev_correct).sum(dim=1)
            concept_acc[:, t] = torch.where(count > 0, correct / count.clamp_min(1.0), concept_acc[:, t])
            concept_seen[:, t] = torch.log1p(count) / denom
        return torch.stack([overall_acc, overall_seen, concept_acc, concept_seen], dim=-1)

    def graph_tangent(
        self,
        edge_index: Optional[torch.Tensor] = None,
        edge_type_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        graph_h = self.graph_encoder(
            self.edge_index if edge_index is None else edge_index,
            self.edge_type_idx if edge_type_idx is None else edge_type_idx,
        )
        return self.manifold.logmap0(graph_h)

    def question_embeddings(
        self,
        edge_index: Optional[torch.Tensor] = None,
        edge_type_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        graph_tan = self.graph_tangent(edge_index, edge_type_idx)
        q = graph_tan[self.question_node_idx]
        q_idx = torch.arange(self.num_questions, device=q.device)
        q = q + self._multi_concept_embedding(q_idx) + self.level_emb(self.question_level_idx) + self.stat_proj(self.question_stats) + self.concept_stat_proj(self._multi_concept_stats(q_idx))
        return q

    def encode_graph(
        self,
        edge_index: Optional[torch.Tensor] = None,
        edge_type_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if edge_index is None:
            return self.graph_encoder(self.edge_index, self.edge_type_idx)
        return self.graph_encoder(edge_index, self.edge_type_idx if edge_type_idx is None else edge_type_idx)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        graph_emb = self.graph_tangent()
        q = graph_emb[self.question_node_idx]
        q_idx = torch.arange(self.num_questions, device=q.device)
        q_emb = q + self._multi_concept_embedding(q_idx) + self.level_emb(self.question_level_idx) + self.stat_proj(self.question_stats) + self.concept_stat_proj(self._multi_concept_stats(q_idx))
        input_q = batch["input_q"].long()
        input_correct = batch["input_correct"].long()
        input_concept = batch["input_concept"].long()
        target_q = batch["target_q"].long()
        target_concept = batch["target_concept"].long()
        mask = batch["mask"].bool()
        if input_q.max() >= self.num_questions or target_q.max() >= self.num_questions:
            raise ValueError(
                f"Question id out of range: max input={int(input_q.max())}, max target={int(target_q.max())}, "
                f"num_questions={self.num_questions}"
            )
        x_tan = F.embedding(input_q, q_emb) + self.ans_emb(input_correct)
        x_hyp = self.manifold.expmap0(x_tan)
        hgru_context = None
        if self.use_hgru_context:
            q_difficulty = 1.0 - self.question_stats[input_q, 0].clamp(0.01, 0.99)
            q_level = (self.question_level_idx[input_q].float() - 1.0) / 3.0
            hgru_context = torch.stack([q_difficulty, q_level], dim=-1)
        tq = self.q_proj(F.embedding(target_q, q_emb))
        head_inputs = []
        if self.use_hgru_output:
            out_hyp, _ = self.hgru(x_hyp, mask, hgru_context)
            head_inputs.append(self.manifold.logmap0(out_hyp))
        head_inputs.append(tq)
        if self.aux_gru is not None:
            aux_out, _ = self.aux_gru(x_tan)
            head_inputs.append(aux_out)
        if self.use_history_features:
            head_inputs.append(self._history_features(input_correct, input_concept, target_concept, mask))
        logits = self.head(torch.cat(head_inputs, dim=-1)).squeeze(-1)
        prior = torch.logit(self.question_stats[target_q, 0].clamp(0.01, 0.99))
        c_prior = torch.logit(self._multi_concept_stats(target_q)[..., 0].clamp(0.01, 0.99))
        logits = logits + self.prior_scale * prior + self.concept_prior_scale * c_prior
        return {"logits": logits, "mask": mask, "q_emb": q_emb, "graph_emb": graph_emb}
