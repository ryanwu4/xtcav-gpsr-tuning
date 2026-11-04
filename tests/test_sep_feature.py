"""fit.energy_gated_separation (model side) against the measured-feature function it mirrors
(twobunch_s2e_rl.xtcav_metrics.energy_gated_image_features) on an image of the same particles."""

import sys

import numpy as np
import torch

from xtcav_gpsr_tuning.fit import energy_gated_separation

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src")


def _two_bunches(n=20000, dx_px=60.0, dy_px=40.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(2, n, generator=g, dtype=torch.float64) * torch.tensor([[12.0], [6.0]], dtype=torch.float64)
    w = torch.randn(2, n // 3, generator=g, dtype=torch.float64) * torch.tensor([[5.0], [3.0]], dtype=torch.float64)
    w = w + torch.tensor([[dx_px], [dy_px]], dtype=torch.float64)
    x = torch.cat([d[0], w[0]])[None]
    y = torch.cat([d[1], w[1]])[None]
    q = torch.cat([torch.full((n,), 3.0), torch.full((n // 3,), 1.0)]).double()[None]
    return x, y, q, n


def test_matches_tagged_separation_when_bands_are_clean():
    x, y, q, nd = _two_bunches()
    px, cal = 30e-6, 14.19
    sep, ok = energy_gated_separation(x * px, y * px, q, nd, 2.0, px, cal)
    assert bool(ok[0])
    assert abs(float(sep[0]) - 60.0 * 30.0 / cal) < 0.03 * 60.0 * 30.0 / cal


def test_matches_measured_feature_on_image():
    from twobunch_s2e_rl.xtcav_metrics import energy_gated_image_features
    x, y, q, nd = _two_bunches(dy_px=25.0)                 # overlapping energy bands
    px, cal = 30e-6, 14.19
    sep, _ = energy_gated_separation(x * px, y * px, q, nd, 2.0, px, cal)
    xe, ye = np.arange(-80, 141), np.arange(-40, 81)
    img, _, _ = np.histogram2d(y[0].numpy(), x[0].numpy(), bins=[ye, xe], weights=q[0].numpy())
    xc, yc = 0.5 * (xe[1:] + xe[:-1]) * px * 1e3, 0.5 * (ye[1:] + ye[:-1]) * px * 1e3
    ref = energy_gated_image_features(img, xc, yc, cal, 1.0)
    assert ref["ok"]
    assert abs(float(sep[0]) - ref["separation_mean_um"]) < 0.03 * ref["separation_mean_um"]


def test_gradient_flows_through_x():
    x, y, q, nd = _two_bunches()
    px, cal = 30e-6, 14.19
    shift = torch.zeros((), dtype=torch.float64, requires_grad=True)
    xs = torch.cat([x[:, :nd], x[:, nd:] + shift], 1) * px
    sep, _ = energy_gated_separation(xs, y * px, q, nd, 2.0, px, cal)
    sep.sum().backward()
    assert float(shift.grad) > 0.0
