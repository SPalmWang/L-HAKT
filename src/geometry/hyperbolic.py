import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HyperbolicError(RuntimeError):
    pass


class LorentzManifold(nn.Module):
    """Hyperboloid model with curvature -c and tangent space at the origin."""

    def __init__(
        self,
        curvature_init: float = 1.0,
        trainable: bool = True,
        eps: float = 1e-6,
        max_tangent_norm: float = 8.0,
    ):
        super().__init__()
        if curvature_init <= 0:
            raise ValueError("curvature_init must be positive")
        raw = math.log(math.exp(curvature_init) - 1.0)
        self.raw_c = nn.Parameter(torch.tensor(float(raw)), requires_grad=trainable)
        self.eps = eps
        self.max_tangent_norm = float(max_tangent_norm)

    @property
    def c(self) -> torch.Tensor:
        return F.softplus(self.raw_c) + self.eps

    def lorentz_inner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != y.shape[-1]:
            raise ValueError(f"Lorentz dimension mismatch: x={x.shape}, y={y.shape}")
        return -x[..., 0] * y[..., 0] + torch.sum(x[..., 1:] * y[..., 1:], dim=-1)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        self._check(x, "project_input")
        orig_dtype = x.dtype
        calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        x_calc = x.to(calc_dtype)
        c = self.c.to(x.device, calc_dtype)
        if x.size(-1) < 2:
            raise ValueError(f"Lorentz points require at least 2 coordinates, got {x.shape}")
        spatial = x_calc[..., 1:]
        time = torch.sqrt((1.0 / c) + torch.sum(spatial * spatial, dim=-1, keepdim=True).clamp_min(0.0))
        out = torch.cat([time, spatial], dim=-1)
        out = out.to(orig_dtype)
        return self._check(out, "project")

    def expmap0(self, u: torch.Tensor) -> torch.Tensor:
        self._check(u, "expmap0_input")
        orig_dtype = u.dtype
        calc_dtype = torch.float32 if u.dtype in (torch.float16, torch.bfloat16) else u.dtype
        u_calc = u.to(calc_dtype)
        c = self.c.to(u.device, calc_dtype)
        sqrt_c = torch.sqrt(c)
        norm_u = torch.linalg.norm(u_calc, dim=-1, keepdim=True)
        safe_norm = norm_u.clamp_min(self.eps)
        direction = torch.where(norm_u > self.eps, u_calc / safe_norm, torch.zeros_like(u_calc))
        scaled_norm = torch.clamp(sqrt_c * norm_u, max=self.max_tangent_norm)
        time = torch.cosh(scaled_norm) / sqrt_c
        spatial = torch.sinh(scaled_norm) * direction / sqrt_c
        return self.project(torch.cat([time, spatial], dim=-1).to(orig_dtype))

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
            finite = x[torch.isfinite(x)]
            max_abs = float(finite.abs().max().detach().cpu()) if finite.numel() else float("nan")
            raise HyperbolicError(f"NaN/Inf detected in {where}; finite_max_abs={max_abs}")
        return x


PoincareBall = LorentzManifold
