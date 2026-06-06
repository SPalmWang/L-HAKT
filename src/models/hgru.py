from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.geometry.hyperbolic import LorentzManifold


class HGRUCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, manifold: LorentzManifold, context_dim: int = 0):
        super().__init__()
        self.manifold = manifold
        self.hidden_dim = hidden_dim
        self.context_dim = int(context_dim)
        gate_dim = input_dim + hidden_dim + self.context_dim
        self.z = nn.Linear(gate_dim, hidden_dim)
        self.r = nn.Linear(gate_dim, hidden_dim)
        self.h = nn.Linear(gate_dim, hidden_dim)

    def forward(self, x_hyp: torch.Tensor, h_hyp: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.manifold.logmap0(x_hyp)
        h = self.manifold.logmap0(h_hyp)
        if self.context_dim:
            if context is None:
                context = torch.zeros(x.size(0), self.context_dim, device=x.device, dtype=x.dtype)
            if context.shape != (x.size(0), self.context_dim):
                raise ValueError(f"HGRU context shape mismatch: {context.shape} != ({x.size(0)}, {self.context_dim})")
            cat = torch.cat([x, h, context], dim=-1)
        else:
            cat = torch.cat([x, h], dim=-1)
        z = torch.sigmoid(self.z(cat))
        r = torch.sigmoid(self.r(cat))
        if self.context_dim:
            cand_in = torch.cat([x, r * h, context], dim=-1)
        else:
            cand_in = torch.cat([x, r * h], dim=-1)
        cand = torch.tanh(self.h(cand_in))
        new_h = (1.0 - z) * h + z * cand
        return self.manifold.expmap0(new_h)


class HGRU(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        manifold: LorentzManifold,
        batch_first: bool = True,
        context_dim: int = 0,
    ):
        super().__init__()
        self.cell = HGRUCell(input_dim, hidden_dim, manifold, context_dim)
        self.manifold = manifold
        self.hidden_dim = hidden_dim
        self.batch_first = batch_first
        self.context_dim = int(context_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.batch_first:
            x = x.transpose(0, 1)
            if context is not None:
                context = context.transpose(0, 1)
        bsz, seq_len, _ = x.shape
        if context is not None and context.shape[:2] != (bsz, seq_len):
            raise ValueError(f"HGRU context time shape mismatch: {context.shape[:2]} != ({bsz}, {seq_len})")
        h = self.manifold.expmap0(torch.zeros(bsz, self.hidden_dim, device=x.device, dtype=x.dtype))
        outputs = []
        for t in range(seq_len):
            step_context = context[:, t] if context is not None else None
            new_h = self.cell(x[:, t], h, step_context)
            if mask is not None:
                m = mask[:, t].float().unsqueeze(-1)
                h = self.manifold.expmap0(m * self.manifold.logmap0(new_h) + (1.0 - m) * self.manifold.logmap0(h))
            else:
                h = new_h
            outputs.append(h)
        return torch.stack(outputs, dim=1), h
