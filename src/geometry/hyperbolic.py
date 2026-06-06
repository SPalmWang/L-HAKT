import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HyperbolicError(RuntimeError):
    pass


class LorentzManifold(nn.Module):
    """Hyperboloid model with curvature -c and tangent space at the origin."""

    def __init__(self, curvature_init: float = 1.0, trainable: bool = True, eps: float = 1e-6):
        super().__init__()
        if curvature_init <= 0:
            raise ValueError("curvature_init must be positive")
        raw = math.log(math.exp(curvature_init) - 1.0)
        self.raw_c = nn.Parameter(torch.tensor(float(raw)), requires_grad=trainable)
        self.eps = eps

    @property
    def c(self) -> torch.Tensor:
        return F.softplus(self.raw_c) + self.eps

    def lorentz_inner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != y.shape[-1]:
            raise ValueError(f"Lorentz dimension mismatch: x={x.shape}, y={y.shape}")
        return -x[..., 0] * y[..., 0] + torch.sum(x[..., 1:] * y[..., 1:], dim=-1)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c.to(x.device, x.dtype)
        if x.size(-1) < 2:
            raise ValueError(f"Lorentz points require at least 2 coordinates, got {x.shape}")
        spatial = x[..., 1:]
        time = torch.sqrt((1.0 / c) + torch.sum(spatial * spatial, dim=-1, keepdim=True).clamp_min(0.0))
        out = torch.cat([time, spatial], dim=-1)
        return self._check(out, "project")

    def expmap0(self, u: torch.Tensor) -> torch.Tensor:
        c = self.c.to(u.device, u.dtype)
        sqrt_c = torch.sqrt(c)
        norm_u = torch.linalg.norm(u, dim=-1, keepdim=True).clamp_min(self.eps)
        scaled_norm = torch.clamp(sqrt_c * norm_u, max=15.0)
        time = torch.cosh(scaled_norm) / sqrt_c
        spatial = torch.sinh(scaled_norm) * u / scaled_norm.clamp_min(self.eps)
        return self.project(torch.cat([time, spatial], dim=-1))

    def logmap0(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project(x)
        c = self.c.to(x.device, x.dtype)
        sqrt_c = torch.sqrt(c)
        spatial = x[..., 1:]
        spatial_norm = torch.linalg.norm(spatial, dim=-1, keepdim=True).clamp_min(self.eps)
        alpha = torch.clamp(sqrt_c * x[..., :1], min=1.0 + self.eps)
        dist = torch.acosh(alpha) / sqrt_c
        out = dist * spatial / spatial_norm
        return self._check(out, "logmap0")

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.project(x)
        y = self.project(y)
        c = self.c.to(x.device, x.dtype)
        sqrt_c = torch.sqrt(c)
        z = torch.clamp(-c * self.lorentz_inner(x, y), min=1.0 + self.eps)
        out = torch.acosh(z) / sqrt_c
        return self._check(out, "distance")

    def _check(self, x: torch.Tensor, where: str) -> torch.Tensor:
        if not torch.isfinite(x).all():
            raise HyperbolicError(f"NaN/Inf detected in {where}")
        return x


PoincareBall = LorentzManifold
