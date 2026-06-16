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
        max_seq_len: int = 200,
        num_concepts: int = 0,
        question_concept_idx: Optional[torch.Tensor] = None,
        question_multi_concept_idx: Optional[torch.Tensor] = None,
        question_level_idx: Optional[torch.Tensor] = None,
        question_stats: Optional[torch.Tensor] = None,
        concept_stats: Optional[torch.Tensor] = None,
        graph_relation_aware: bool = True,
        use_hgru_context: bool = True,
        use_hgru_output: bool = True,
        history_feature_mode: str = "enhanced",
        use_history_features: bool = True,
        use_aux_gru: bool = True,
        use_concept_attention: bool = True,
        use_rasch_residual: bool = True,
        rasch_scale_init: float = 1.0,
        init_rasch_difficulty_from_stats: bool = True,
        use_lightweight_skill_state: bool = True,
        use_target_history_attention: bool = True,
        use_source_embedding: bool = True,
        use_dynamic_skill_state: bool = True,
        use_dynamic_rasch_logit: bool = True,
        dynamic_rasch_scale: float = 2.0,
        dynamic_logit_mode: str = "residual",
        dynamic_use_graph_question: bool = True,
        dynamic_init_difficulty_from_stats: bool = False,
        use_start_token_input: bool = True,
        prior_scale_init: float = 0.3,
        concept_prior_scale_init: float = 0.1,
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
        self.history_feature_mode = str(history_feature_mode)
        self.use_aux_gru = bool(use_aux_gru)
        self.use_concept_attention = bool(use_concept_attention)
        self.use_rasch_residual = bool(use_rasch_residual)
        self.init_rasch_difficulty_from_stats = bool(init_rasch_difficulty_from_stats)
        self.use_lightweight_skill_state = bool(use_lightweight_skill_state)
        self.use_target_history_attention = bool(use_target_history_attention)
        self.use_source_embedding = bool(use_source_embedding)
        self.use_dynamic_skill_state = bool(use_dynamic_skill_state)
        self.use_dynamic_rasch_logit = bool(use_dynamic_rasch_logit)
        self.dynamic_rasch_scale = float(dynamic_rasch_scale)
        self.dynamic_logit_mode = str(dynamic_logit_mode)
        if self.dynamic_logit_mode not in {"residual", "replace"}:
            raise ValueError(f"dynamic_logit_mode must be 'residual' or 'replace', got {self.dynamic_logit_mode}")
        self.dynamic_use_graph_question = bool(dynamic_use_graph_question)
        self.dynamic_init_difficulty_from_stats = bool(dynamic_init_difficulty_from_stats)
        self.use_start_token_input = bool(use_start_token_input)
        self.max_seq_len = int(max_seq_len)
        if self.use_history_features:
            if self.history_feature_mode == "basic":
                self.history_feature_dim = 4
            elif self.history_feature_mode == "enhanced":
                self.history_feature_dim = 9
            else:
                raise ValueError(
                    f"history_feature_mode must be 'basic' or 'enhanced', got {self.history_feature_mode}"
                )
        else:
            self.history_feature_dim = 0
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
        self.concept_attn_q = nn.Linear(embed_dim, embed_dim)
        self.concept_attn_k = nn.Linear(embed_dim, embed_dim)
        self.concept_attn_v = nn.Linear(embed_dim, embed_dim)
        self.level_emb = nn.Embedding(5, embed_dim, padding_idx=0)
        self.stat_proj = nn.Linear(2, embed_dim)
        self.concept_stat_proj = nn.Linear(2, embed_dim)
        self.register_buffer("start_q_emb", torch.zeros(embed_dim), persistent=False)
        self.prior_scale = nn.Parameter(torch.tensor(float(prior_scale_init)))
        self.concept_prior_scale = nn.Parameter(torch.tensor(float(concept_prior_scale_init)))
        self.hgru = HGRU(embed_dim, hidden_dim, self.manifold, batch_first=True, context_dim=2 if self.use_hgru_context else 0)
        self.aux_gru = nn.GRU(embed_dim, hidden_dim, batch_first=True) if self.use_aux_gru else None
        self.q_proj = nn.Linear(embed_dim, hidden_dim)
        self.history_attn_q = nn.Linear(hidden_dim, hidden_dim)
        self.history_attn_k = nn.Linear(hidden_dim, hidden_dim)
        self.history_attn_v = nn.Linear(hidden_dim, hidden_dim)
        self.source_emb = nn.Embedding(2, hidden_dim) if self.use_source_embedding else None
        self.dynamic_skill_enabled = self.use_dynamic_skill_state or self.use_dynamic_rasch_logit
        if self.dynamic_skill_enabled:
            self.dynamic_skill_dropout = nn.Dropout(dropout)
            self.dynamic_answer_emb = nn.Embedding(2, hidden_dim)
            self.dynamic_question_emb = nn.Embedding(num_questions, hidden_dim)
            self.dynamic_concept_emb = nn.Embedding(max(int(num_concepts), 0) + 1, hidden_dim, padding_idx=0)
            self.dynamic_question_linear = nn.Linear(hidden_dim, hidden_dim)
            self.dynamic_concept_linear = nn.Linear(hidden_dim, hidden_dim)
            self.dynamic_question_change = nn.Linear(hidden_dim, hidden_dim)
            self.dynamic_question_difficulty_gate = nn.Embedding(num_questions, 1)
            self.dynamic_skill_state_init = nn.Parameter(torch.empty(max(int(num_concepts), 0) + 1, hidden_dim))
            self.dynamic_time_state = nn.Parameter(torch.empty(max(self.max_seq_len, 1) + 1, hidden_dim))
            self.dynamic_global_state_init = nn.Parameter(torch.empty(1, hidden_dim))
            self.dynamic_global_forget = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.dynamic_skill_forget = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.dynamic_prediction_gate = nn.Linear(3 * hidden_dim, hidden_dim)
            self.dynamic_skill_update = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            )
            self.dynamic_global_update = nn.Linear(hidden_dim, hidden_dim)
            self.dynamic_state_proj = nn.Linear(2 * hidden_dim, hidden_dim)
            self.dynamic_ability_head = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.dynamic_question_difficulty = nn.Embedding(num_questions, 1)
            self._reset_dynamic_skill_parameters()
        else:
            self.dynamic_skill_dropout = None
            self.dynamic_answer_emb = None
            self.dynamic_question_emb = None
            self.dynamic_concept_emb = None
            self.dynamic_question_linear = None
            self.dynamic_concept_linear = None
            self.dynamic_question_change = None
            self.dynamic_question_difficulty_gate = None
            self.dynamic_global_forget = None
            self.dynamic_skill_forget = None
            self.dynamic_prediction_gate = None
            self.dynamic_skill_update = None
            self.dynamic_global_update = None
            self.dynamic_state_proj = None
            self.dynamic_ability_head = None
            self.dynamic_question_difficulty = None
        self.skill_state_dim = hidden_dim if self.use_lightweight_skill_state else 0
        self.skill_state_proj = (
            nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            if self.use_lightweight_skill_state
            else None
        )
        head_in_dim = (
            hidden_dim
            + (hidden_dim if self.use_hgru_output else 0)
            + (hidden_dim if self.use_aux_gru else 0)
            + self.history_feature_dim
            + self.skill_state_dim
            + (hidden_dim if self.use_target_history_attention else 0)
            + (hidden_dim if self.use_source_embedding else 0)
            + (hidden_dim if self.use_dynamic_skill_state else 0)
        )
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.rasch_scale = nn.Parameter(torch.tensor(float(rasch_scale_init)))
        self.question_difficulty = nn.Embedding(num_questions, 1)
        if self.init_rasch_difficulty_from_stats:
            self._init_question_difficulty_from_stats()
        self.ability_head = nn.Sequential(
            nn.Linear(head_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _reset_dynamic_skill_parameters(self) -> None:
        nn.init.xavier_uniform_(self.dynamic_question_emb.weight)
        nn.init.xavier_uniform_(self.dynamic_concept_emb.weight)
        nn.init.xavier_uniform_(self.dynamic_question_difficulty_gate.weight)
        nn.init.xavier_uniform_(self.dynamic_skill_state_init)
        nn.init.xavier_uniform_(self.dynamic_time_state)
        nn.init.xavier_uniform_(self.dynamic_global_state_init)
        for module in (
            self.dynamic_question_linear,
            self.dynamic_concept_linear,
            self.dynamic_question_change,
            self.dynamic_global_forget,
            self.dynamic_skill_forget,
            self.dynamic_prediction_gate,
            self.dynamic_skill_update,
            self.dynamic_global_update,
            self.dynamic_state_proj,
            self.dynamic_ability_head,
        ):
            for sub in module.modules():
                if isinstance(sub, nn.Linear):
                    nn.init.xavier_uniform_(sub.weight)
                    if sub.bias is not None:
                        nn.init.zeros_(sub.bias)
        if self.dynamic_init_difficulty_from_stats:
            acc = self.question_stats[:, 0].clamp(0.01, 0.99)
            difficulty = (1.0 - acc).clamp(0.01, 0.99)
            with torch.no_grad():
                self.dynamic_question_difficulty.weight.copy_(torch.logit(difficulty).view(-1, 1))
        else:
            nn.init.xavier_uniform_(self.dynamic_question_difficulty.weight)

    def _target_history_attention(
        self,
        target_hidden: torch.Tensor,
        history_hidden: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if target_hidden.shape != history_hidden.shape:
            raise ValueError(
                f"target/history attention shape mismatch: target={target_hidden.shape}, history={history_hidden.shape}"
            )
        bsz, seq_len, hidden_dim = target_hidden.shape
        q = self.history_attn_q(target_hidden)
        k = self.history_attn_k(history_hidden)
        v = self.history_attn_v(history_hidden)
        scores = torch.matmul(q, k.transpose(-1, -2)) / max(float(hidden_dim) ** 0.5, 1e-6)

        causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=target_hidden.device).tril()
        attn_mask = causal.unsqueeze(0) & mask.bool().unsqueeze(1)
        scores = scores.masked_fill(~attn_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = attn * attn_mask.float()
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.matmul(attn, v)

    def _init_question_difficulty_from_stats(self) -> None:
        acc = self.question_stats[:, 0].clamp(0.01, 0.99)
        difficulty = -torch.logit(acc).view(-1, 1)
        with torch.no_grad():
            self.question_difficulty.weight.copy_(difficulty)

    def _skill_aware_question_embeddings(self) -> torch.Tensor:
        if not self.dynamic_skill_enabled:
            raise RuntimeError("Skill-aware question embeddings requested but dynamic branch is disabled")
        question_base = self.dynamic_question_emb.weight
        skill_base = self.dynamic_concept_emb.weight
        concept_idx = self.question_multi_concept_idx.clamp(0, skill_base.size(0) - 1)
        concept_mask = concept_idx.gt(0)
        concept_mask_f = concept_mask.float()
        concept_emb = self.dynamic_concept_emb(concept_idx)
        skill_mean = (concept_emb * concept_mask_f.unsqueeze(-1)).sum(dim=1)
        skill_mean = skill_mean / concept_mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        q_proj = self.dynamic_question_linear(question_base)
        k_proj = self.dynamic_concept_linear(skill_base)
        scores = q_proj @ k_proj.t() / max(float(q_proj.size(-1)) ** 0.5, 1e-6)
        full_mask = torch.zeros(
            self.num_questions,
            skill_base.size(0),
            device=question_base.device,
            dtype=torch.bool,
        )
        q_arange = torch.arange(self.num_questions, device=question_base.device).unsqueeze(-1).expand_as(concept_idx)
        if bool(concept_mask.any().item()):
            full_mask[q_arange[concept_mask], concept_idx[concept_mask]] = True
        scores = scores.masked_fill(~full_mask, -1e9)
        attn = F.softmax(scores, dim=-1) * full_mask.float()
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        skill_attn = attn @ skill_base
        question_diff = torch.sigmoid(self.dynamic_question_difficulty_gate.weight)
        out = skill_attn + question_diff * self.dynamic_question_change(skill_mean)
        return self.dynamic_skill_dropout(out)

    def _multi_concept_embedding(self, question_idx: torch.Tensor) -> torch.Tensor:
        concept_idx = self.question_multi_concept_idx[question_idx]
        mask = concept_idx.gt(0).float().unsqueeze(-1)
        emb = self.concept_emb(concept_idx) * mask
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return emb.sum(dim=-2) / denom

    def _multi_concept_attention_embedding(
        self,
        question_idx: torch.Tensor,
        base_q: torch.Tensor,
    ) -> torch.Tensor:
        concept_idx = self.question_multi_concept_idx[question_idx]
        mask = concept_idx.gt(0)
        concept_emb = self.concept_emb(concept_idx.clamp_min(0))

        q = self.concept_attn_q(base_q).unsqueeze(-2)
        k = self.concept_attn_k(concept_emb)
        v = self.concept_attn_v(concept_emb)

        scale = float(k.size(-1)) ** 0.5
        scores = (q * k).sum(dim=-1) / max(scale, 1e-6)
        scores = scores.masked_fill(~mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = attn * mask.float()
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return (attn.unsqueeze(-1) * v).sum(dim=-2)

    def _get_concept_embedding(self, question_idx: torch.Tensor, base_q: torch.Tensor) -> torch.Tensor:
        if self.use_concept_attention:
            return self._multi_concept_attention_embedding(question_idx, base_q)
        return self._multi_concept_embedding(question_idx)

    def _multi_concept_stats(self, question_idx: torch.Tensor) -> torch.Tensor:
        concept_idx = self.question_multi_concept_idx[question_idx]
        mask = concept_idx.gt(0).float().unsqueeze(-1)
        stats = self.concept_stats[concept_idx] * mask
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return stats.sum(dim=-2) / denom

    @staticmethod
    def _as_multi_concepts(concept_idx: torch.Tensor) -> torch.Tensor:
        if concept_idx.dim() == 2:
            return concept_idx.unsqueeze(-1)
        if concept_idx.dim() == 3:
            return concept_idx
        raise ValueError(f"Expected concept tensor with shape [B,T] or [B,T,K], got {tuple(concept_idx.shape)}")

    def _match_target_concepts(
        self,
        prev_concepts: torch.Tensor,
        target_concepts: torch.Tensor,
        prev_mask: torch.Tensor,
    ) -> torch.Tensor:
        if target_concepts.dim() == 1:
            target_concepts = target_concepts.unsqueeze(-1)
        if prev_concepts.dim() != 3 or target_concepts.dim() != 2:
            raise ValueError(
                f"Concept match shape mismatch: prev={tuple(prev_concepts.shape)}, "
                f"target={tuple(target_concepts.shape)}"
            )
        eq = prev_concepts.unsqueeze(-1).eq(target_concepts.unsqueeze(1).unsqueeze(1))
        valid = prev_concepts.gt(0).unsqueeze(-1) & target_concepts.gt(0).unsqueeze(1).unsqueeze(1)
        return (eq & valid).any(dim=(-1, -2)).float() * prev_mask.float()

    def _history_features(
        self,
        input_correct: torch.Tensor,
        input_concept: torch.Tensor,
        target_concept: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return history features with shape [batch, seq_len, feature_dim].

        basic mode:
            1. overall_acc
            2. overall_seen
            3. concept_acc
            4. concept_seen

        enhanced mode additionally includes:
            5. recent3_acc
            6. recent5_acc
            7. target_concept_gap
            8. target_concept_last_correct
            9. target_concept_recent_acc
        """
        hist_mask = mask.float()
        hist_correct = input_correct.float() * hist_mask
        input_concept = self._as_multi_concepts(input_concept.long())
        target_concept = self._as_multi_concepts(target_concept.long())

        bsz, seq_len = input_correct.shape
        device = input_correct.device
        dtype = hist_correct.dtype

        cum_count = torch.cumsum(hist_mask, dim=1).clamp_min(1.0)
        cum_correct = torch.cumsum(hist_correct, dim=1)

        overall_acc = cum_correct / cum_count

        denom = torch.log(
            torch.tensor(float(seq_len + 1), device=device, dtype=dtype)
        ).clamp_min(1e-6)
        overall_seen = torch.log1p(cum_count) / denom

        concept_acc = torch.full_like(overall_acc, 0.5)
        concept_seen = torch.zeros_like(overall_acc)

        if self.history_feature_mode == "enhanced":
            recent3_acc = torch.full_like(overall_acc, 0.5)
            recent5_acc = torch.full_like(overall_acc, 0.5)
            target_concept_gap = torch.ones_like(overall_acc)
            target_concept_last_correct = torch.full_like(overall_acc, 0.5)
            target_concept_recent_acc = torch.full_like(overall_acc, 0.5)

        for t in range(seq_len):
            prev_concepts = input_concept[:, : t + 1, :]
            prev_correct = hist_correct[:, : t + 1]
            prev_mask = hist_mask[:, : t + 1]

            matched = self._match_target_concepts(prev_concepts, target_concept[:, t, :], prev_mask)
            count = matched.sum(dim=1)
            correct = (matched * prev_correct).sum(dim=1)

            concept_acc[:, t] = torch.where(
                count > 0,
                correct / count.clamp_min(1.0),
                concept_acc[:, t],
            )
            concept_seen[:, t] = torch.log1p(count) / denom

            if self.history_feature_mode != "enhanced":
                continue

            # recent-k overall accuracy over valid interactions.
            for k, out_tensor in ((3, recent3_acc), (5, recent5_acc)):
                recent_correct_values = []
                for b in range(bsz):
                    valid_idx = torch.nonzero(prev_mask[b] > 0, as_tuple=False).squeeze(-1)
                    if valid_idx.numel() == 0:
                        recent_correct_values.append(torch.tensor(0.5, device=device, dtype=dtype))
                    else:
                        selected = valid_idx[-k:]
                        recent_correct_values.append(prev_correct[b, selected].mean())
                out_tensor[:, t] = torch.stack(recent_correct_values, dim=0)

            # target concept gap, last correctness, and recent concept correctness.
            gap_values = []
            last_correct_values = []
            recent_concept_acc_values = []

            for b in range(bsz):
                valid_matched_idx = torch.nonzero(matched[b] > 0, as_tuple=False).squeeze(-1)

                if valid_matched_idx.numel() == 0:
                    gap_values.append(torch.tensor(1.0, device=device, dtype=dtype))
                    last_correct_values.append(torch.tensor(0.5, device=device, dtype=dtype))
                    recent_concept_acc_values.append(torch.tensor(0.5, device=device, dtype=dtype))
                else:
                    last_idx = valid_matched_idx[-1]
                    gap = float(t - int(last_idx.item()))
                    gap = min(max(gap, 0.0), float(seq_len)) / float(max(seq_len, 1))
                    gap_values.append(torch.tensor(gap, device=device, dtype=dtype))

                    last_correct_values.append(prev_correct[b, last_idx])

                    recent_idx = valid_matched_idx[-3:]
                    recent_concept_acc_values.append(prev_correct[b, recent_idx].mean())

            target_concept_gap[:, t] = torch.stack(gap_values, dim=0)
            target_concept_last_correct[:, t] = torch.stack(last_correct_values, dim=0)
            target_concept_recent_acc[:, t] = torch.stack(recent_concept_acc_values, dim=0)

        basic_features = [
            overall_acc,
            overall_seen,
            concept_acc,
            concept_seen,
        ]

        if self.history_feature_mode == "basic":
            return torch.stack(basic_features, dim=-1)

        enhanced_features = basic_features + [
            recent3_acc,
            recent5_acc,
            target_concept_gap,
            target_concept_last_correct,
            target_concept_recent_acc,
        ]

        return torch.stack(enhanced_features, dim=-1)

    def _lightweight_skill_state_features(
        self,
        input_correct: torch.Tensor,
        input_concept: torch.Tensor,
        target_concept: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        input_concept = self._as_multi_concepts(input_concept.long())
        target_concept = self._as_multi_concepts(target_concept.long())
        input_correct = input_correct.float()
        hist_mask = mask.bool()

        bsz, seq_len = input_correct.shape
        device = input_correct.device
        dtype = input_correct.dtype
        num_concept_slots = self.concept_emb.num_embeddings
        denom = torch.log(torch.tensor(float(seq_len + 1), device=device, dtype=dtype)).clamp_min(1e-6)

        counts = torch.zeros(bsz, num_concept_slots, device=device, dtype=dtype)
        corrects = torch.zeros_like(counts)
        last_correct = torch.full_like(counts, 0.5)
        out = torch.zeros(bsz, seq_len, 3, device=device, dtype=dtype)

        batch_idx = torch.arange(bsz, device=device)
        for t in range(seq_len):
            step_concepts = input_concept[:, t, :].clamp(0, num_concept_slots - 1)
            step_correct = input_correct[:, t]
            step_valid = hist_mask[:, t].unsqueeze(-1) & step_concepts.gt(0)
            for k in range(step_concepts.size(-1)):
                concept_k = step_concepts[:, k]
                valid_k = step_valid[:, k]
                if not bool(valid_k.any().item()):
                    continue
                update = valid_k.to(dtype)
                counts.scatter_add_(1, concept_k.unsqueeze(1), update.unsqueeze(1))
                corrects.scatter_add_(1, concept_k.unsqueeze(1), (step_correct * update).unsqueeze(1))
                last_correct[batch_idx[valid_k], concept_k[valid_k]] = step_correct[valid_k]

            target_k = target_concept[:, t, :].clamp(0, num_concept_slots - 1)
            target_valid = target_k.gt(0)
            target_count = counts.gather(1, target_k)
            target_correct = corrects.gather(1, target_k)
            target_last = last_correct.gather(1, target_k)

            mastery = torch.where(
                target_count > 0,
                target_correct / target_count.clamp_min(1.0),
                torch.full_like(target_count, 0.5),
            )
            seen = torch.log1p(target_count) / denom
            last = torch.where(target_count > 0, target_last, torch.full_like(target_last, 0.5))

            valid_f = target_valid.to(dtype)
            valid_count = valid_f.sum(dim=1).clamp_min(1.0)
            has_target = target_valid.any(dim=1)
            out[:, t, 0] = torch.where(
                has_target,
                (mastery * valid_f).sum(dim=1) / valid_count,
                torch.full((bsz,), 0.5, device=device, dtype=dtype),
            )
            out[:, t, 1] = torch.where(
                has_target,
                (seen * valid_f).sum(dim=1) / valid_count,
                torch.zeros(bsz, device=device, dtype=dtype),
            )
            out[:, t, 2] = torch.where(
                has_target,
                (last * valid_f).sum(dim=1) / valid_count,
                torch.full((bsz,), 0.5, device=device, dtype=dtype),
            )

        return out

    def _target_skill_mask(self, target_concept: torch.Tensor, num_concepts: int) -> torch.Tensor:
        if target_concept.dim() != 3:
            raise ValueError(f"Expected target_concept shape [B,T,K], got {tuple(target_concept.shape)}")
        bsz, seq_len, k_count = target_concept.shape
        concept_idx = target_concept.clamp(0, num_concepts - 1)
        mask = torch.zeros(bsz, seq_len, num_concepts, device=target_concept.device, dtype=torch.bool)
        batch_idx = torch.arange(bsz, device=target_concept.device).view(bsz, 1).expand(bsz, k_count)
        for t in range(seq_len):
            step = concept_idx[:, t, :]
            valid = step.gt(0)
            if bool(valid.any().item()):
                mask[:, t, :][batch_idx[valid], step[valid]] = True
        return mask

    def _masked_skill_attention(
        self,
        query: torch.Tensor,
        skill_state: torch.Tensor,
        skill_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_dim = query.size(-1)
        scores = torch.bmm(query.unsqueeze(1), skill_state.transpose(1, 2)) / max(float(hidden_dim), 1e-6)
        scores = scores.masked_fill(~skill_mask.unsqueeze(1), -1e9)
        attn = F.softmax(scores, dim=-1) * skill_mask.float().unsqueeze(1)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return attn

    def _dynamic_skill_state_loop(
        self,
        target_q: torch.Tensor,
        target_correct: torch.Tensor,
        target_concept: torch.Tensor,
        target_hidden: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hidden_dim = target_hidden.shape
        device = target_hidden.device
        dtype = target_hidden.dtype
        num_concepts = self.dynamic_skill_state_init.size(0)
        concept_mask = self._target_skill_mask(target_concept, num_concepts)

        skill_state = self.dynamic_skill_state_init.to(device=device, dtype=dtype).unsqueeze(0).repeat(bsz, 1, 1)
        all_state = self.dynamic_global_state_init.to(device=device, dtype=dtype).repeat(bsz, 1)
        last_skill_time = torch.zeros(bsz, num_concepts, device=device, dtype=torch.long)
        time_state = self.dynamic_time_state.to(device=device, dtype=dtype)
        one_step = torch.ones(bsz, device=device, dtype=torch.long).clamp_max(time_state.size(0) - 1)
        all_gap_embed = F.embedding(one_step, time_state)

        states = []
        rasch_logits = []
        for t in range(seq_len):
            step_valid = mask[:, t].bool()
            skill_mask = concept_mask[:, t, :] & step_valid.unsqueeze(-1)
            now_q = target_hidden[:, t, :]

            gap = t - skill_mask.long() * last_skill_time
            gap = gap.clamp(0, time_state.size(0) - 1)
            skill_time_gap_embed = F.embedding(gap, time_state)

            forget_all_state = all_state * self.dynamic_global_forget(
                self.dynamic_skill_dropout(torch.cat([all_state, all_gap_embed], dim=-1))
            )
            effect_all_state = forget_all_state.unsqueeze(1).expand(-1, num_concepts, -1)
            skill_forget = torch.sigmoid(
                self.dynamic_skill_forget(
                    self.dynamic_skill_dropout(torch.cat([skill_state, skill_time_gap_embed, effect_all_state], dim=-1))
                )
            )
            skill_state = torch.where(skill_mask.unsqueeze(-1), skill_state * skill_forget, skill_state)

            pred_attn = self._masked_skill_attention(now_q, skill_state, skill_mask)
            now_need_state = torch.bmm(pred_attn, skill_state).squeeze(1)
            all_attn = torch.sigmoid(
                self.dynamic_prediction_gate(
                    self.dynamic_skill_dropout(torch.cat([now_need_state, forget_all_state, now_q], dim=-1))
                )
            )
            combined_state = torch.cat(
                [(1.0 - all_attn) * now_need_state, all_attn * forget_all_state],
                dim=-1,
            )
            states.append(self.dynamic_state_proj(combined_state))

            ability = torch.sigmoid(self.dynamic_ability_head(torch.cat([combined_state, now_q], dim=-1))).squeeze(-1)
            difficulty = torch.sigmoid(self.dynamic_question_difficulty(target_q[:, t]).squeeze(-1))
            rasch_logits.append(self.dynamic_rasch_scale * (ability - difficulty))

            t_value = torch.full_like(last_skill_time, t)
            last_skill_time = torch.where(skill_mask, t_value, last_skill_time)

            now_x = now_q + self.dynamic_answer_emb(target_correct[:, t].long().clamp(0, 1))
            updated_all_state = forget_all_state + torch.tanh(self.dynamic_global_update(self.dynamic_skill_dropout(now_x)))
            all_state = torch.where(step_valid.unsqueeze(-1), updated_all_state, all_state)

            to_get = self.dynamic_skill_update(self.dynamic_skill_dropout(now_x)).unsqueeze(1)
            update_attn = self._masked_skill_attention(to_get.squeeze(1), skill_state, skill_mask)
            now_get = torch.bmm(update_attn.transpose(1, 2), to_get)
            skill_state = torch.where(skill_mask.unsqueeze(-1), skill_state + now_get, skill_state)

        return torch.stack(states, dim=1), torch.stack(rasch_logits, dim=1)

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
        q = q + self._get_concept_embedding(q_idx, q) + self.level_emb(self.question_level_idx) + self.stat_proj(self.question_stats) + self.concept_stat_proj(self._multi_concept_stats(q_idx))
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
        input_q = batch["input_q"].long()
        input_correct = batch["input_correct"].long()
        target_q = batch["target_q"].long()
        target_correct = batch["target_correct"].long()
        mask = batch["mask"].bool()
        if input_q.max() >= self.num_questions or target_q.max() >= self.num_questions:
            raise ValueError(
                f"Question id out of range: max input={int(input_q.max())}, max target={int(target_q.max())}, "
                f"num_questions={self.num_questions}"
            )
        input_concept_multi = self.question_multi_concept_idx[input_q]
        target_concept_multi = self.question_multi_concept_idx[target_q]
        if (
            self.use_dynamic_rasch_logit
            and self.dynamic_logit_mode == "replace"
            and not self.dynamic_use_graph_question
        ):
            q_emb = self._skill_aware_question_embeddings()
            target_hidden = F.embedding(target_q, q_emb)
            dynamic_state, dynamic_rasch_logit = self._dynamic_skill_state_loop(
                target_q,
                target_correct,
                target_concept_multi,
                target_hidden,
                mask,
            )
            return {"logits": dynamic_rasch_logit, "mask": mask, "q_emb": q_emb, "graph_emb": q_emb}

        graph_emb = self.graph_tangent()
        q = graph_emb[self.question_node_idx]
        q_idx = torch.arange(self.num_questions, device=q.device)
        q_emb = q + self._get_concept_embedding(q_idx, q) + self.level_emb(self.question_level_idx) + self.stat_proj(self.question_stats) + self.concept_stat_proj(self._multi_concept_stats(q_idx))
        input_q_emb = F.embedding(input_q, q_emb)
        start_input = input_concept_multi.le(0).all(dim=-1) & mask
        if self.use_start_token_input:
            input_q_emb = torch.where(start_input.unsqueeze(-1), self.start_q_emb.view(1, 1, -1), input_q_emb)
        x_tan = input_q_emb + self.ans_emb(input_correct)
        x_hyp = self.manifold.expmap0(x_tan)
        hgru_context = None
        if self.use_hgru_context:
            q_difficulty = 1.0 - self.question_stats[input_q, 0].clamp(0.01, 0.99)
            q_level = (self.question_level_idx[input_q].float() - 1.0) / 3.0
            if self.use_start_token_input:
                q_difficulty = torch.where(start_input, torch.full_like(q_difficulty, 0.5), q_difficulty)
                q_level = torch.where(start_input, torch.zeros_like(q_level), q_level)
            hgru_context = torch.stack([q_difficulty, q_level], dim=-1)
        tq = self.q_proj(F.embedding(target_q, q_emb))
        head_inputs = []
        hgru_tan = None
        if self.use_hgru_output or self.use_target_history_attention:
            out_hyp, _ = self.hgru(x_hyp, mask, hgru_context)
            hgru_tan = self.manifold.logmap0(out_hyp)
        if self.use_hgru_output:
            head_inputs.append(hgru_tan)
        head_inputs.append(tq)
        if self.use_target_history_attention:
            if hgru_tan is None:
                raise RuntimeError("HGRU output is required for target history attention")
            head_inputs.append(self._target_history_attention(tq, hgru_tan, mask))
        if self.aux_gru is not None:
            aux_out, _ = self.aux_gru(x_tan)
            head_inputs.append(aux_out)
        dynamic_state = None
        dynamic_rasch_logit = None
        if self.use_dynamic_skill_state or self.use_dynamic_rasch_logit:
            dynamic_target_hidden = tq if self.dynamic_use_graph_question else F.embedding(target_q, self._skill_aware_question_embeddings())
            dynamic_state, dynamic_rasch_logit = self._dynamic_skill_state_loop(
                target_q,
                target_correct,
                target_concept_multi,
                dynamic_target_hidden,
                mask,
            )
            if self.use_dynamic_skill_state:
                head_inputs.append(dynamic_state)
        if self.use_history_features:
            history_features = batch.get("history_features")
            if history_features is None:
                history_features = self._history_features(input_correct, input_concept_multi, target_concept_multi, mask)
            else:
                expected_dim = self.history_feature_dim
                if history_features.size(-1) != expected_dim:
                    raise ValueError(
                        f"history_features dim mismatch: got {history_features.size(-1)}, expected {expected_dim}"
                    )
                history_features = history_features.float()
            head_inputs.append(history_features)
        if self.skill_state_proj is not None:
            skill_state_features = batch.get("skill_state_features")
            if skill_state_features is None:
                skill_state_features = self._lightweight_skill_state_features(
                    input_correct,
                    input_concept_multi,
                    target_concept_multi,
                    mask,
                )
            else:
                if skill_state_features.size(-1) != 3:
                    raise ValueError(
                        f"skill_state_features dim mismatch: got {skill_state_features.size(-1)}, expected 3"
                    )
                skill_state_features = skill_state_features.float()
            head_inputs.append(self.skill_state_proj(skill_state_features))
        if self.source_emb is not None:
            source_id = batch.get("source_id")
            if source_id is None:
                source_id = torch.zeros_like(target_q)
            source_id = source_id.long().clamp(0, 1)
            head_inputs.append(self.source_emb(source_id))
        head_input = torch.cat(head_inputs, dim=-1)
        logits = self.head(head_input).squeeze(-1)
        if self.use_rasch_residual:
            ability = self.ability_head(head_input).squeeze(-1)
            difficulty = self.question_difficulty(target_q).squeeze(-1)
            logits = logits + self.rasch_scale * (ability - difficulty)
        if self.use_dynamic_rasch_logit:
            if dynamic_rasch_logit is None:
                raise RuntimeError("Dynamic Rasch logit requested but skill-state loop did not run")
            if self.dynamic_logit_mode == "replace":
                return {"logits": dynamic_rasch_logit, "mask": mask, "q_emb": q_emb, "graph_emb": graph_emb}
            logits = logits + dynamic_rasch_logit
        prior = torch.logit(self.question_stats[target_q, 0].clamp(0.01, 0.99))
        c_prior = torch.logit(self._multi_concept_stats(target_q)[..., 0].clamp(0.01, 0.99))
        logits = logits + self.prior_scale * prior + self.concept_prior_scale * c_prior
        return {"logits": logits, "mask": mask, "q_emb": q_emb, "graph_emb": graph_emb}
