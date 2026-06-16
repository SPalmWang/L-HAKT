import torch

from src.geometry.hyperbolic import LorentzManifold


def test_logmap0_expmap0_roundtrip():
    manifold = LorentzManifold(curvature_init=1.0, trainable=True)
    x = torch.randn(16, 8) * 0.05
    y = manifold.logmap0(manifold.expmap0(x))
    assert torch.allclose(x, y, atol=1e-4, rtol=1e-4)
    assert manifold.c.item() > 0


def test_expmap0_outputs_hyperboloid_points():
    manifold = LorentzManifold(curvature_init=1.0, trainable=False)
    x = torch.randn(16, 8) * 0.05
    y = manifold.expmap0(x)
    inner = manifold.lorentz_inner(y, y)
    target = torch.full_like(inner, -1.0 / manifold.c.item())
    assert y.shape[-1] == x.shape[-1] + 1
    assert torch.allclose(inner, target, atol=1e-4, rtol=1e-4)
