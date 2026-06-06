import torch
import torch.nn as nn
import torch.nn.functional as F

from src.geometry.hyperbolic import LorentzManifold


class HyperbolicGraphEncoder(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        embed_dim: int,
        layers: int,
        manifold: LorentzManifold,
        dropout: float = 0.0,
        num_edge_types: int = 1,
        relation_aware: bool = True,
    ):
        super().__init__()
        self.manifold = manifold
        self.relation_aware = bool(relation_aware)
        self.emb = nn.Embedding(num_nodes, embed_dim)
        self.rel_emb = nn.Embedding(max(int(num_edge_types), 1), embed_dim)
        self.layers = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(layers)])
        self.rel_msg = nn.Linear(embed_dim, embed_dim)
        self.rel_gate = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, edge_index: torch.Tensor, edge_type_idx: torch.Tensor | None = None) -> torch.Tensor:
        if edge_type_idx is None:
            edge_type_idx = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        edge_type_idx = edge_type_idx.to(device=edge_index.device, dtype=torch.long)
        if edge_type_idx.numel() != edge_index.size(1):
            raise ValueError(f"edge_type_idx length mismatch: {edge_type_idx.numel()} != {edge_index.size(1)}")
        h = self.manifold.expmap0(self.emb.weight)
        for layer in self.layers:
            tangent = self.manifold.logmap0(h)
            src, dst = edge_index
            if self.relation_aware:
                rel = self.rel_emb(edge_type_idx.clamp(0, self.rel_emb.num_embeddings - 1))
                gate = torch.sigmoid(self.rel_gate(rel))
                edge_msg = self.rel_msg(tangent[src] * gate + rel)
            else:
                edge_msg = tangent[src]
            msg = torch.zeros_like(tangent)
            deg = torch.zeros(tangent.size(0), 1, device=tangent.device, dtype=tangent.dtype)
            msg.index_add_(0, dst, edge_msg)
            deg.index_add_(0, dst, torch.ones_like(deg[dst]))
            agg = msg / deg.clamp_min(1.0)
            tangent = F.relu(layer(tangent + agg))
            tangent = self.dropout(tangent)
            h = self.manifold.expmap0(tangent)
        return h
