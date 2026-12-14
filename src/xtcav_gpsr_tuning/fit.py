"""Stage-C MAP fit harness (plan C2).

Forward model per scan step s and streak sign ±:
    knobs_rec(s) + δ  →  flow (CRN frozen z per bunch)  →  cloud_to_beam
    →  Cheetah segment (δ_tr on Q2/Q1/Q0FF k1; TDC at ±V_eff, per-sample φ_s)
    →  render_two_bunch (single kde call, ν_y y-scale, configured anchor)

Objective:
    L = mean_{s,±} MAE(img, target) + w_q·|split − split_target| + λ·Σ_j (δ_j/σ_j)²

Conventions (critic-reviewed):
* δ parameterized in PHYSICAL units, tanh-bounded to ±bound_frac of the knob box
  FULL span (delta_phys = delta_norm*(hi-lo)); prior σ_j in physical units from the config (TODO-flagged drafts).
* ν_y and V_eff carry NO prior (a bound ν_y would push kicker-type η_y signatures
  into the movers and corrupt the kicker-elimination gate).
* Fit z-buffers are frozen per fit; TARGETS must come from an independent draw
  (self-recovery) or Bmad (truth recovery) — never the fit's own buffer.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from . import paths
from .convert import cloud_to_beam
from .screen import (ScreenGrid, _weighted_mean, com_center_image, image_zlobe_split,
                     render_two_bunch)
from .segment import (back_drift, build_segment_from_spec, element_by_name,
                      load_spec, numerical_rmatrix)

paths.ensure_import_roots()

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fit_stageC.yaml"


@dataclass
class FitSetup:
    flow: object
    segment: object
    grid: ScreenGrid
    spec: dict
    norm: dict
    fit_knobs: list          # names of the 17 δ_up dims
    knob_index: list         # their column indices in the 23-dim frame
    sigma_norm: torch.Tensor  # prior σ per fitted knob, in NORMALIZED knob units
    bound_norm: torch.Tensor  # tanh bound per fitted knob, normalized units
    dtr_names: list = field(default_factory=lambda: ["Q2FF", "Q1FF", "Q0FF"])
    device: str = "cpu"
    dtype: torch.dtype = torch.float64
    # PRISTINE δ_tr quad strengths, captured once at load time. ForwardModel
    # writes q.k1 = k1_base*(1+dtr) onto the SHARED segment during every
    # forward, so reading the baseline off the segment at construction made
    # each new model inherit the previous fit's quads — δ_tr compounded
    # multiplicatively across fits in a process (found 2026-08-07: the v2
    # ensemble's +44% Q0FF was accumulated, not fitted).
    k1_pristine: list | None = None
    # Stage D2 (CNF bundles). charges: knobs_norm (B, n_knob) -> (q_drive, q_witness)
    # injected charges [nC], (B,) each — knob-dependent for per_sample tables
    # (drive_fraction, total charge), constant for the xtcav23 flow. baseline_norm:
    # (n_knob,) normalized baseline row (u=0.5 everywhere for xtcav23).
    charges: object = None
    baseline_norm: torch.Tensor | None = None
    # optional asymmetric δ bounds (normalized units; ForwardModel.delta_norm)
    bound_lo: torch.Tensor | None = None
    bound_hi: torch.Tensor | None = None

    @property
    def latent_dim(self) -> int:
        return int(self.flow.hparams.get("beam_latent_dim", 0) or 0)


class RightMinusLeftSextupoles(torch.nn.Module):
    """Fit-facing inputs for a bundle whose right-side BC20 sextupoles are their own strengths (energy-feedback frame,
    35 inputs; Stage G 11-17): the fit keeps the Stage G MFFF inputs S{1,2,3}ER_dkG = right minus left, box +-300 kG/m
    (the range the training rows cover), so the session priors on the left strengths and on the left-right
    differences carry over unchanged and the fit cannot leave the trained region. Every call that takes normalized
    knobs is translated to the flow's own frame; everything else is the flow's."""
    DK = 300.0

    def __init__(self, flow, norm: dict):
        super().__init__()
        self.flow = flow
        keys = norm["knob_keys"]
        self.pairs = [(keys.index(f"S{i}ERkG"), keys.index(f"S{i}ELkG")) for i in (1, 2, 3)]
        self.register_buffer("lo", torch.tensor(norm["knob_low"], dtype=torch.float64))
        self.register_buffer("hi", torch.tensor(norm["knob_high"], dtype=torch.float64))

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("flow"), name)

    def native(self, knobs: torch.Tensor) -> torch.Tensor:
        lo, hi = self.lo.to(knobs), self.hi.to(knobs)
        cols = list(knobs.unbind(-1))
        for jr, jl in self.pairs:
            right = lo[jl] + knobs[..., jl] * (hi[jl] - lo[jl]) + self.DK * (2.0 * knobs[..., jr] - 1.0)
            cols[jr] = (right - lo[jr]) / (hi[jr] - lo[jr])
        return torch.stack(cols, -1)

    def fit_norm(self, norm: dict) -> dict:
        out = {**norm, "knob_keys": list(norm["knob_keys"]), "knob_low": list(norm["knob_low"]), "knob_high": list(norm["knob_high"])}
        for i, (jr, _) in zip((1, 2, 3), self.pairs):
            out["knob_keys"][jr], out["knob_low"][jr], out["knob_high"][jr] = f"S{i}ER_dkG", -self.DK, self.DK
        return out

    def sample_bunch(self, knobs, *args, **kw):
        return self.flow.sample_bunch(self.native(knobs), *args, **kw)

    def latent_prior_params(self, knobs, k):
        return self.flow.latent_prior_params(self.native(knobs), k)

    def feasibility(self, knobs):
        return self.flow.feasibility(self.native(knobs))


def _load_flow(cfg: dict, device: str):
    """(flow, norm, baseline dict | None). cfg['cnf_bundle'] loads a twobunch_cnf
    bundle (Stage D2); otherwise the xtcav23 checkpoint + norm from twobunch-s2e-rl
    via the frozen legacy class (Stage C/D)."""
    if cfg.get("cnf_bundle"):
        import twobunch_cnf
        m = twobunch_cnf.load_model(cfg["cnf_bundle"], device=device)
        baseline = {k["name"]: k["baseline"] for k in m.meta["knobs"]}
        if "S1ERkG" in m.norm["knob_keys"]:          # energy-feedback frame: keep the fit's right-minus-left inputs
            flow = RightMinusLeftSextupoles(m.flow, m.norm)
            for i in (1, 2, 3):
                baseline[f"S{i}ER_dkG"] = baseline.pop(f"S{i}ERkG") - baseline[f"S{i}ELkG"]
            return flow, flow.fit_norm(m.norm), baseline
        return m.flow, m.norm, baseline
    from twobunch_s2e_rl.surrogate.model import TwoBunchFlow

    flow = TwoBunchFlow.load_from_checkpoint(
        str(paths.TWOBUNCH_ROOT / cfg["checkpoint"]), map_location=device)
    norm = json.loads((paths.TWOBUNCH_ROOT / cfg["norm_json"]).read_text())
    return flow, norm, None


def _charges_fn(norm: dict, device: str):
    from twobunch_cnf.charges import injected_charges_nC

    lo = torch.tensor(norm["knob_low"], dtype=torch.float64, device=device)
    hi = torch.tensor(norm["knob_high"], dtype=torch.float64, device=device)
    return injected_charges_nC(norm, norm["knob_keys"], lo, hi)


def charges_from_pulses(norm: dict, device: str):
    """knobs_norm (B, n_knob) -> (q_drive, q_witness) injected charges [nC] as the simulation splits them.

    The drive-fraction input f is the height of the drive laser pulse (distgen t_dist weights d2 = f, d1 = 1 - f,
    each Gaussian normalized by its peak) and every macroparticle carries the same charge, so the drive's charge
    share is f sd / (f sd + (1 - f) sw), sd / sw the drive / witness pulse lengths. injected_charges_nC has the
    share f itself, which is exact only for equal pulse lengths (register item 1; docs/stageG_log.md 11-23 10:30).
    Its 1.001 / 0.999 weight convention is kept."""
    keys = list(norm["knob_keys"])
    lo, hi = (torch.tensor(norm[k], dtype=torch.float64, device=device) for k in ("knob_low", "knob_high"))
    jq, jf, jd, jw = (keys.index(k) for k in ("distgen:total_charge:value", "drive_fraction",
                                               "distgen:t_dist:dists:d2:sigma_t:value", "distgen:t_dist:dists:d1:sigma_t:value"))

    def q(knobs_norm):
        phys = lambda j: lo[j].to(knobs_norm) + knobs_norm[:, j] * (hi[j] - lo[j]).to(knobs_norm)
        Q, f, sd, sw = phys(jq) / 1000.0, phys(jf), phys(jd), phys(jw)
        share = f * sd / (f * sd + (1.0 - f) * sw)
        return Q * share * 1.001, Q * (1.0 - share) * 0.999

    return q


def load_setup(config_path: str | Path = DEFAULT_CONFIG, device: str = "cpu") -> tuple:
    cfg = yaml.safe_load(Path(config_path).read_text())
    flow, norm, baseline = _load_flow(cfg, device)
    if cfg.get("baseline_override"):      # prior centres that differ from the bundle's box centre (config block)
        baseline = {**baseline, **{k: float(v) for k, v in cfg["baseline_override"].items()}}
    flow = flow.to(device).eval()
    for p in flow.parameters():
        p.requires_grad_(False)
    spec = load_spec(paths.REPO_ROOT / cfg["segment_spec"])
    segment, _ = build_segment_from_spec(spec, dtype=torch.float64,
                                         device=torch.device(device))
    extra = float(cfg.get("dtotr2_extra_drift_m", 0.0) or 0.0)
    if extra > 0:
        # Stage-D: the real DTOTR2 sits downstream of the model's DTOTR
        # (d_nom anchor; CALIBRATION_INVESTIGATION) — append the fixed drift
        import cheetah
        d = cheetah.Drift(length=torch.tensor(extra, dtype=torch.float64,
                                              device=torch.device(device)),
                          name="DTOTR2_CORR")
        d.tracking_method = "drift_kick_drift"
        segment = cheetah.Segment(elements=[segment, d], name=segment.name + "_ext")
    grid = ScreenGrid(bandwidth_m=cfg["bandwidth_um"] * 1e-6, device=device)

    keys = norm["knob_keys"]
    fit_knobs = cfg["fit_knobs"]
    idx = [keys.index(k) for k in fit_knobs]
    lo = np.array(norm["knob_low"]); hi = np.array(norm["knob_high"])
    span = (hi - lo)[idx]
    # float() casts guard against PyYAML's scientific-notation string trap (0.6e6)
    if cfg.get("voltage_V") != "calibrate":  # Stage-D: resolved via calibrate_veff
        cfg["voltage_V"] = float(cfg["voltage_V"])
    cfg["lambda_grid"] = [float(v) for v in cfg["lambda_grid"]]
    sigma_norm = torch.tensor(
        [float(cfg["sigma_phys"][k]) / float(s) for k, s in zip(fit_knobs, span)],
        dtype=torch.float64, device=device)
    bound_norm = torch.tensor(
        [cfg.get("delta_bound_frac", 0.45)] * len(fit_knobs),
        dtype=torch.float64, device=device)
    if baseline is None:
        baseline_norm = torch.full((len(keys),), 0.5, dtype=torch.float64, device=device)
    else:
        baseline_norm = torch.tensor(
            [(float(baseline[k]) - l) / (h - l) for k, l, h in
             zip(keys, norm["knob_low"], norm["knob_high"])],
            dtype=torch.float64, device=device)
    setup = FitSetup(flow=flow, segment=segment, grid=grid, spec=spec, norm=norm,
                     fit_knobs=fit_knobs, knob_index=idx,
                     sigma_norm=sigma_norm, bound_norm=bound_norm, device=device,
                     charges=_charges_fn(norm, device), baseline_norm=baseline_norm)
    setup.k1_pristine = [element_by_name(segment, n).k1.detach().clone()
                         for n in setup.dtr_names]
    return cfg, setup


def scale_bunch(cloud: torch.Tensor, log_sdelta: torch.Tensor,
                log_ex: torch.Tensor) -> torch.Tensor:
    """v2 physics nuisances applied to ONE bunch's cloud (..., N, 6) in
    (x, y, z, px, py, pz): scale the pz spread by exp(log_sdelta) (projected
    energy-spread deficit — the y-span gap is δ-content, not a y-scale: the
    thin-direction slice thickness matches real exactly at low compression)
    and the (x, px) spread by exp(log_ex) (emittance scale), each about THIS
    bunch's own centroid (critic: a global two-bunch centroid would scale the
    inter-bunch separation/tilt — an orbit property degenerate with movers)."""
    m = cloud.mean(dim=-2, keepdim=True)
    sx = torch.exp(log_ex)
    sd = torch.exp(log_sdelta)
    one = torch.ones_like(sx)
    s = torch.stack([sx, one, one, sx, one, sd])
    return m + (cloud - m) * s


def shift_rows(img: torch.Tensor, shifts_px: torch.Tensor) -> torch.Tensor:
    """Shift each row of (..., ny, nx) images along x by shifts_px (..., ny)
    pixels (positive = content moves to +col), linear interpolation, zero fill.
    The torch twin of the deployed ``xtcav.apply_row_shift`` (output column c
    samples input column c - shift); differentiable w.r.t. the image."""
    nx = img.shape[-1]
    c = torch.arange(nx, dtype=img.dtype, device=img.device)
    src = c - shifts_px.to(img).unsqueeze(-1)
    i0 = torch.floor(src)
    w = src - i0
    i0 = i0.long()

    def take(i):
        valid = (i >= 0) & (i < nx)
        return torch.gather(img, -1, i.clamp(0, nx - 1)) * valid

    return (1.0 - w) * take(i0) + w * take(i0 + 1)


def _row_fits(im: np.ndarray, an, min_signal_frac: float = 0.005):
    """``xtcav.fit_row_distortion`` (default arguments) re-implemented line for line,
    also returning each fitted row's full Gaussian parameters (x0, I0, sigma, y0) for
    the implicit gradient. Returns (x0 per row with NaN = no fit, {row: popt})."""
    H, W = im.shape
    x_pix = np.arange(W, dtype=float)
    cen = np.full(H, np.nan)
    popts = {}
    thr = float(min_signal_frac) * float(np.sum(im)) if np.sum(im) > 0 else 0.0
    for iy in range(H):
        line = im[iy, :].astype(float)
        if not (float(np.sum(line)) > thr):
            continue
        try:
            p0 = (float(np.argmax(line)), float(np.max(line)), float(W / 10.0),
                  float(np.median(line)))
            _, popt = an.fit_gaussian(x_pix, line, p0=p0)
            x0 = float(popt[0])
        except Exception:
            continue
        if 0 < x0 < W:
            cen[iy] = x0
            popts[iy] = popt
    return cen, popts


def _fit_sensitivity(popts: dict, lines: torch.Tensor) -> torch.Tensor:
    """(R, nx) d x0 / d lineout of the least-squares Gaussian fit at its optimum, by
    the implicit function theorem: dθ*/dy = (JᵀJ + Σ_i r_i ∇²f_i)⁻¹ Jᵀ (r = f − y),
    first row. lines: (R, nx) the fitted lineouts (rows of popts, in order). A pseudo-inverse
    instead of a solve: a degenerate row fit (e.g. a faint, blurred row) has a singular
    Hessian and gets the minimum-norm sensitivity instead of failing the whole fit."""
    from torch.func import hessian, jacrev, vmap

    x = torch.arange(lines.shape[-1], dtype=torch.float64, device=lines.device)
    th = torch.as_tensor(np.stack(list(popts.values())), dtype=torch.float64,
                         device=lines.device)

    def f(t, x):
        return t[1] * torch.exp(-0.5 * ((x - t[0]) / t[2]) ** 2) + t[3]

    def g(t, x, r):
        return (r * f(t, x)).sum()

    J = vmap(jacrev(f), in_dims=(0, None))(th, x)                     # (R, nx, 4)
    r = vmap(f, in_dims=(0, None))(th, x) - lines.double()           # (R, nx)
    A = J.transpose(1, 2) @ J + vmap(hessian(g), in_dims=(0, None, 0))(th, x, r)
    return (torch.linalg.pinv(A) @ J.transpose(1, 2))[:, 0, :]        # (R, nx)


def _interp_matrix(finite: np.ndarray) -> np.ndarray:
    """(H, H) A with shift = -(A @ x0) + const reproducing compute_distortion_shifts'
    np.interp fill (linear between fitted rows, nearest outside)."""
    H = finite.size
    A = np.zeros((H, H))
    idx = np.where(finite)[0]
    for r in range(H):
        if finite[r]:
            A[r, r] = 1.0
        elif r < idx[0]:
            A[r, idx[0]] = 1.0
        elif r > idx[-1]:
            A[r, idx[-1]] = 1.0
        else:
            j1 = idx[np.searchsorted(idx, r)]
            j0 = idx[np.searchsorted(idx, r) - 1]
            A[r, j0], A[r, j1] = (j1 - r) / (j1 - j0), (r - j0) / (j1 - j0)
    return A


def gaussian_blur_fft(img: torch.Tensor, var_rows, var_cols, pad: int = 40) -> torch.Tensor:
    """Separable Gaussian blur of (..., ny, nx) images with variances [px²] along the rows axis
    (energy) and the columns axis (time / x), via a zero-padded FFT: exact identity at var = 0
    and differentiable in the variances there."""
    ny, nx = img.shape[-2:]
    x = torch.nn.functional.pad(img, (pad, pad, pad, pad))
    fy = torch.fft.fftfreq(ny + 2 * pad, dtype=img.dtype, device=img.device)
    fx = torch.fft.rfftfreq(nx + 2 * pad, dtype=img.dtype, device=img.device)
    H = torch.exp(-2.0 * np.pi ** 2 * (var_rows * fy[:, None] ** 2 + var_cols * fx[None, :] ** 2))
    out = torch.fft.irfft2(torch.fft.rfft2(x) * H, s=x.shape[-2:])
    return out[..., pad:pad + ny, pad:pad + nx]


def _row_job(im: np.ndarray):
    """The CPU part of off_row_shifts for one image: row fits and deployed shifts (None if no
    row fits). Module-level so the optional worker pool can pickle it."""
    from .targets_real import _import_deployed

    xtcav, _ = _import_deployed()
    import analysis as an

    d, popts = _row_fits(im, an)
    if not np.isfinite(d).any():
        return d, popts, None
    return d, popts, xtcav.compute_distortion_shifts(im, d)["shifts_px"]


_ROW_POOL = None


def _row_pool():
    """Process pool for the row fits if XTCAV_ROWFIT_WORKERS > 0 (same values, in parallel)."""
    global _ROW_POOL
    n = int(os.environ.get("XTCAV_ROWFIT_WORKERS", "0"))
    if n > 0 and _ROW_POOL is None:
        import concurrent.futures
        import multiprocessing
        _ROW_POOL = concurrent.futures.ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"))
    return _ROW_POOL if n > 0 else None


def off_row_shifts(off_imgs: torch.Tensor) -> torch.Tensor:
    """(B, ny, nx) TCAV-off images -> (B, ny) per-row shifts [px] from the SAME
    deployed routines the real targets use (``xtcav.fit_row_distortion`` +
    ``compute_distortion_shifts``, default arguments; NaN -> 0).

    The VALUE is exactly the deployed shift. The GRADIENT is the deployed op's own
    first-order response: each fitted row's Gaussian centre is differentiated
    implicitly (_fit_sensitivity), the unfitted rows follow through the same
    linear interpolation (_interp_matrix), and shift = -(x0 - ref) + const
    (projection-peak reference and ROI offset are piecewise constant). Detaching
    the shifts entirely (the first version) dropped a first-order term — the
    off-image drive-witness offset the correction erases moves with the movers —
    and gave e.g. the wrong sign for S2EL_xOffset vs central finite differences
    (port review 2026-10-29)."""
    arr = off_imgs.detach().cpu().numpy()
    out = np.zeros(arr.shape[:-1])
    terms = []
    pool = _row_pool()
    for b, (d, popts, sh) in enumerate(pool.map(_row_job, list(arr)) if pool else map(_row_job, arr)):
        if sh is None:
            continue
        out[b] = np.where(np.isfinite(sh), sh, 0.0)
        terms.append((b, d, popts))
    val = torch.as_tensor(out, dtype=off_imgs.dtype, device=off_imgs.device)
    if not off_imgs.requires_grad or not terms:
        return val
    # one batched implicit-gradient solve over every fitted row of every image
    bi = torch.tensor([b for b, _, popts in terms for _ in popts], device=off_imgs.device)
    ri = torch.tensor([r for _, _, popts in terms for r in popts], device=off_imgs.device)
    lines = off_imgs[bi, ri]                                              # (sum R, nx)
    allp = {(b, r): p for b, _, popts in terms for r, p in popts.items()}
    w = _fit_sensitivity(allp, lines.detach()).to(off_imgs.dtype)         # (sum R, nx)
    x0_lin = (w * lines).sum(-1)                                          # value-free, grad = w
    dx = x0_lin - x0_lin.detach()
    st, k = [], 0
    rows_of = {}
    for b, d, popts in terms:
        rows = list(popts)
        A = torch.as_tensor(_interp_matrix(np.isfinite(d))[:, rows], dtype=off_imgs.dtype,
                            device=off_imgs.device)                      # (H, R)
        rows_of[b] = -(A @ dx[k:k + len(rows)])
        k += len(rows)
    st = torch.stack([rows_of[b] if b in rows_of else torch.zeros_like(val[b]) for b in range(val.shape[0])])
    return val + st


LATENT_MODES = (None, "mean", "shared", "shared_resid")


def energy_gated_separation(x, y, q, nd, smooth_px, pixel_m, cal_scaled):
    """Per row, the drive-witness separation [bunch um] as the measured feature defines it
    (twobunch_s2e_rl.xtcav_metrics.energy_gated_image_features, mean version), from tracked particles
    x, y [m] (y on the image's energy axis) with charges q, drive = the first nd columns: split the
    energy projection (1-px bins, Gaussian smoothing smooth_px) at its minimum between the two most
    prominent peaks (detached), separation = |difference of the two bands' charge-weighted mean x| /
    cal_scaled. Rows without two peaks fall back to the drive-witness centroid difference.
    Returns (sep (B,), split_ok (B,) bool)."""
    from scipy import ndimage, signal
    z = x / cal_scaled * 1e6
    ypx = (y / pixel_m).detach().cpu().numpy()
    qn = q.detach().cpu().numpy()
    seps, ok = [], []
    for j in range(x.shape[0]):
        zd = (z[j, :nd] * q[j, :nd]).sum() / q[j, :nd].sum()
        zw = (z[j, nd:] * q[j, nd:]).sum() / q[j, nd:].sum()
        edges = np.arange(np.floor(ypx[j].min()) - 10, np.ceil(ypx[j].max()) + 11)
        h = ndimage.gaussian_filter(np.histogram(ypx[j], bins=edges, weights=qn[j])[0], sigma=smooth_px)
        pks = signal.find_peaks(h)[0]
        if len(pks) < 2:
            seps.append((zw - zd).abs()), ok.append(False)
            continue
        a, b = np.sort(pks[np.argsort(signal.peak_prominences(h, pks)[0])[::-1][:2]])
        lo = torch.as_tensor(ypx[j] < edges[a + int(np.argmin(h[a:b + 1]))] + 0.5, device=x.device)
        ql, qh = q[j] * lo, q[j] * ~lo
        seps.append(((z[j] * qh).sum() / qh.sum() - (z[j] * ql).sum() / ql.sum()).abs()), ok.append(True)
    return torch.stack(seps), torch.tensor(ok)


class ForwardModel(torch.nn.Module):
    """δ, δ_tr, V_eff, ν_y → stack of (steps × signs) unit-sum images + charge split."""

    def __init__(self, setup: FitSetup, base_knobs_norm: torch.Tensor,
                 voltage_V: float, phi_deg: float = 0.0, n_particles: int = 1024,
                 anchor: str = "com", fit_veff: bool = False, seed: int = 0,
                 image_anchor: bool = False, l2ref_nuisance: bool = False,
                 phi_ensemble: list | None = None,
                 base_off_norm: torch.Tensor | None = None,
                 fit_sdelta: bool = False, fit_ex: bool = False,
                 l1ref_nuisance: bool = False, latent_mode: str | None = None,
                 resid_tau: float = 0.3, row_center: bool = False,
                 scan_deg: torch.Tensor | None = None, l2_gain_sigma: float = 0.25,
                 fit_blur: bool = False, blur_prior_px: float = 5.0,
                 run_idx: torch.Tensor | None = None, run_gain: bool = False,
                 beam_frame: bool = False, frame_pad_px: tuple = (100, 40),
                 row_center_rows: torch.Tensor | None = None):
        """Stage-D extensions (all default-off, Stage-C behavior unchanged):
        image_anchor — render anchor='none' then COM-center the IMAGE (the shared
          Stage-D anchor op; particle-space anchors don't exist on the real side);
        l2ref_nuisance — one fitted scalar shift [deg] on the L2PhaseSet column
          (tight prior applied in map_loss);
        phi_ensemble — list of TDC phase offsets [deg] to average images over
          (forward-modeled residual jitter);
        base_off_norm — (W,n_knob) conditioning for the TCAV-off loss channel.

        Stage-D2 extensions (CNF bundles; all default-off):
        l1ref_nuisance — one fitted scalar shift [deg] on the L1PhaseSet column
          (the BC11 BLEN feedback re-phases L1 when the injector moves);
        latent_mode — the beam latent of a beam-latent flow, REQUIRED for one
          (left unset, sample_bunch would redraw it from the global RNG on every
          call and the loss would no longer be deterministic in the parameters):
          'mean' = the prior mean of p(s|knobs) at each step's knobs; 'shared' =
          one fitted latent per bunch for the whole scan; 'shared_resid' =
          shared + a per-step residual with prior width resid_tau × the prior σ;
        row_center — the deployed off-shot row-distortion correction on the
          MODEL images, from the model's own TCAV-off image at each step (the
          real targets always carry it, from the real off shots);
        scan_deg — (B,) nominal L2 scan offsets [deg]: when given, a fitted L2
          scan GAIN g scales them, L2_i = L2_ref + shift + g * scan_i (the machine
          multiknob moves only the LI12-14 subboosters; the sim moves all of L2),
          prior (g - 1) ~ N(0, l2_gain_sigma) under λ;
        fit_blur — a fitted Gaussian resolution on the rendered screen image, one σ per
          axis (energy rows, time/x columns) for the streaked and for the TCAV-off images
          separately, prior σ ~ N(0, blur_prior_px) per axis under the calibration λ.

        Stage-D3 extension (several scans in one batch; default-off):
        run_idx — (B,) integer run index of every base row: the L1 and L2 shifts become one
          per run (shape (n_runs,)), everything else stays shared. base_off must equal base;
        run_gain — with run_idx, one L2 scan gain per run as well.

        Stage-E extension (default-off):
        beam_frame — image_anchor the way the real targets are made (targets_real.anchor_and_crop):
          render on a frame larger than the analysis grid by frame_pad_px (x, y) on each side,
          centred on the step's TCAV-off charge centroid (one frame for the +V, -V and off images,
          like the camera frame; offset detached), row correction and blur there, then COM-centre
          and crop the analysis grid out of its centre and renormalise. Without it the render
          window is the analysis grid on the screen axis, and an off-axis model beam loses charge
          off its edge before the anchor (E331: 35-50 %, results/stageE/diag/clip_*).
          frame_pad_px (100, 40) -> 500 x 240 px: +35 % time per row at 8-row chunks vs the
          axis render at 12 (scripts/stageE_frame_timing.py; (150, 80) does not fit 12-row chunks).
        row_center_rows — (B,) bool: with row_center, apply the row correction only on these base rows
          (E331: only runs with a step-matched TCAV-off reference on the real side; Ryan 11-03)."""
        super().__init__()
        self.s = setup
        self.register_buffer("base", base_knobs_norm.to(setup.device))  # (B,n_knob)
        self.n = n_particles
        self.anchor = anchor
        self.phi = phi_deg / 360.0
        self.image_anchor = image_anchor
        self.phi_ensemble = phi_ensemble
        self.row_center = row_center
        self.beam_frame = bool(beam_frame)
        if row_center_rows is not None:
            row_center_rows = torch.as_tensor(row_center_rows, dtype=torch.bool, device=setup.device)
            assert row_center_rows.shape == (base_knobs_norm.shape[0],), "one flag per base row"
        self.row_center_rows = row_center_rows
        if self.beam_frame:
            g = setup.grid
            self._frame_grid = ScreenGrid(pixel_m=g.pixel_m, nx=g.nx + 2 * int(frame_pad_px[0]),
                                          ny=g.ny + 2 * int(frame_pad_px[1]), bandwidth_m=g.bandwidth_m,
                                          dtype=g.dtype, device=g.device)
        if base_off_norm is not None:
            self.register_buffer("base_off", base_off_norm.to(setup.device))
        else:
            self.base_off = None
        keys = setup.norm["knob_keys"]
        self._l2_col = keys.index("L2PhaseSet")
        self._l2_span_deg = float(setup.norm["knob_high"][self._l2_col]
                                  - setup.norm["knob_low"][self._l2_col])
        if run_idx is not None:
            run_idx = torch.as_tensor(run_idx, dtype=torch.long, device=setup.device)
            assert run_idx.shape == (base_knobs_norm.shape[0],), "one run index per base row"
            self.register_buffer("run_idx", run_idx)
        else:
            self.run_idx = None
        shift_shape = () if run_idx is None else (int(run_idx.max()) + 1,)
        self.l2_shift_deg = torch.nn.Parameter(
            torch.zeros(shift_shape, dtype=torch.float64), requires_grad=l2ref_nuisance)
        self._l1_col = keys.index("L1PhaseSet")
        self._l1_span_deg = float(setup.norm["knob_high"][self._l1_col]
                                  - setup.norm["knob_low"][self._l1_col])
        self.l1_shift_deg = torch.nn.Parameter(
            torch.zeros(shift_shape, dtype=torch.float64), requires_grad=l1ref_nuisance)
        # L2 scan gain (g - 1), fitted only when the scan offsets are given
        self.l2_gain_sigma = float(l2_gain_sigma)
        self.l2_gain_bound = None   # hard bound on |gain - centre| (l2_gain_m1 is then the tanh argument, as for veff)
        self.l2_gain_centre_m1 = 0.0   # prior centre of the scan gain, minus 1; l2_gain_m1 is the deviation from it
        self.session_bound = None   # hard bound on the session offsets, in prior sigma about the prior mean
        if scan_deg is not None:
            self.register_buffer("scan_deg", torch.as_tensor(scan_deg, dtype=torch.float64,
                                                             device=setup.device))
        else:
            self.scan_deg = None
        gain_shape = shift_shape if run_gain else ()
        assert not run_gain or run_idx is not None, "run_gain needs run_idx"
        self.l2_gain_m1 = torch.nn.Parameter(torch.zeros(gain_shape, dtype=torch.float64),
                                             requires_grad=scan_deg is not None)
        # screen resolution σ = blur_prior_px · |blur_u| [px], rows (streaked, off) × (energy,
        # time/x): linear in the parameter so an Adam step moves σ by ~lr · blur_prior_px (a
        # softplus variance started at 0.04 px² grew only ×e^lr per step); starts at σ = 0.2 px
        self.fit_blur = bool(fit_blur)
        self.blur_prior_px = float(blur_prior_px)
        self.blur_u = torch.nn.Parameter(torch.full((2, 2), 0.2 / self.blur_prior_px,
                                                    dtype=torch.float64), requires_grad=fit_blur)
        g = torch.Generator().manual_seed(seed)
        ld = setup.flow.latent_dim
        self.register_buffer("zd", torch.randn(n_particles, ld, generator=g))
        self.register_buffer("zw", torch.randn(n_particles, ld, generator=g))

        nfit = len(setup.fit_knobs)
        self.delta_raw = torch.nn.Parameter(torch.zeros(nfit, dtype=torch.float64))
        self.dtr = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))  # frac k1
        self.log_nu_y = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.log_nu_y_centre = 0.0  # prior centre of log_nu_y (D1203: a measured energy axis, DAQ E331_20445)
        # v2 per-bunch physics nuisances (scale_bunch); default-off = v1 behavior
        self.log_sdelta = torch.nn.Parameter(torch.zeros((), dtype=torch.float64),
                                             requires_grad=fit_sdelta)
        self.log_ex = torch.nn.Parameter(torch.zeros((), dtype=torch.float64),
                                         requires_grad=fit_ex)
        # V_eff as a RELATIVE factor: an absolute volts parameter (2.2e7) cannot be
        # moved by Adam (step bounded by lr ~0.04 V/iter — found via gate (vii)
        # failing with V_eff frozen at exactly its init in every fit)
        self.register_buffer("v_nominal", torch.tensor(float(voltage_V),
                                                       dtype=torch.float64))
        self.veff_frac = torch.nn.Parameter(torch.zeros((), dtype=torch.float64),
                                            requires_grad=fit_veff)
        self.veff_bound = None    # Stage F: hard bound on the voltage fraction (veff_frac is then the tanh argument)
        # Per-sign streak (12-03 beam, Ryan 12-04): the two TCAV signs' calibrations differ (936 / 1024 um/deg), so
        # each sign's voltage is v_nominal x sign_v_ratio[slot] x (1 + sign_v_bound * tanh(sign_v_frac[slot])),
        # slot 0 = sign +1, 1 = sign -1. Defaults (ratio 1, frac frozen at 0) leave every other fit unchanged.
        self.register_buffer("sign_v_ratio", torch.ones(2, dtype=torch.float64))
        self.sign_v_frac = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64), requires_grad=False)
        self.sign_v_bound = 0.0

        # beam latent (Stage D2)
        if latent_mode not in LATENT_MODES:
            raise ValueError(f"latent_mode {latent_mode!r} not in {LATENT_MODES}")
        dl = setup.latent_dim
        if dl and latent_mode is None:
            raise ValueError("beam-latent flow: pass latent_mode explicitly "
                             "(None would redraw the latent from the global RNG)")
        if not dl and latent_mode is not None:
            raise ValueError(f"latent_mode={latent_mode!r} but the flow has no beam latent")
        self.latent_mode = latent_mode
        self.resid_tau = float(resid_tau)
        if latent_mode in ("shared", "shared_resid"):
            # Parameterized in PRIOR-σ units about the scan-averaged prior mean:
            # s = s0 + σ̄ ⊙ s_lat, with s0 / σ̄ the prior mean / σ averaged over the
            # scan at δ = 0 (fixed buffers). The witness prior σ is ~0.04-0.07, so
            # an absolute-units parameter moved ~1σ per Adam step at lr 0.04 and
            # restart jitter of 0.3 was 2-5σ (port review). s_lat = 0 starts at
            # the scan-averaged prior mean (not the 'mean' arm, which follows each
            # step's own prior mean).
            with torch.no_grad():
                kb = self.base.to(torch.float32)
                pp = [setup.flow.latent_prior_params(kb, k) for k in (0, 1)]
                s0 = torch.stack([mp.mean(0) for mp, _ in pp]).double()
                sig = torch.stack([torch.exp(0.5 * lp).mean(0) for _, lp in pp]).double()
            self.register_buffer("s0", s0)                           # (2, dl)
            self.register_buffer("s_sig", sig)                       # (2, dl)
            self.s_lat = torch.nn.Parameter(torch.zeros_like(s0))   # (2, dl), σ units
        if latent_mode == "shared_resid":
            if base_off_norm is not None and not torch.equal(base_off_norm, base_knobs_norm):
                # forward_off indexes the residuals with base_off rows (port review #7)
                raise ValueError("shared_resid needs base_off == base")
            self.s_resid = torch.nn.Parameter(                       # σ units
                torch.zeros(2, self.base.shape[0], dl, dtype=torch.float64))

        self._tdc = element_by_name(setup.segment, "XTCAVF")
        self._quads = [element_by_name(setup.segment, n) for n in setup.dtr_names]
        # ALWAYS the pristine strengths — never whatever a previous model left
        # on the shared segment (see FitSetup.k1_pristine).
        if setup.k1_pristine is None:
            setup.k1_pristine = [q.k1.detach().clone() for q in self._quads]
        self._k1_base = [k.detach().clone() for k in setup.k1_pristine]
        for q, k in zip(self._quads, self._k1_base):
            q.k1 = k.clone()  # leave the shared segment in its pristine state
        norm = setup.norm
        self.q_full = (float(norm["drive_full_charge_nC"]) * 1e-9,
                       float(norm["witness_full_charge_nC"]) * 1e-9)
        # per_sample tables: T is a fraction of THAT row's injected charge, which
        # moves with drive_fraction / total charge (twobunch_cnf.charges)
        self._per_sample = norm.get("transmission") == "per_sample"
        self.E_ref = float(setup.spec["meta"]["ref_energy_eV"])
        # HANDOFF-PLANE CORRECTION (audit 2026-08-07, critical). The xtcav23
        # campaign saves clouds at the XTCAVF element EXIT ("save_beams_at:
        # [XTCAVF]", V=0 in the campaign, so exit == entrance + an exact
        # tdc_length drift), while the fit segment STARTS at the XTCAVF
        # entrance (it contains the TDC). The exit cloud must therefore be
        # back-drifted by one TDC length before tracking, or the beam receives
        # 1.0334 m of extra transport: R34 is 31% wrong (−4.435 exit vs −3.068
        # entrance; R33·L + R34_exit = R34_entrance closes exactly), R12 only
        # 2.1%, i.e. a y-plane-dominated error. Documented as the intended
        # convention in configs/datagen/xtcav23_pilot.yaml and in the plan, but
        # never implemented in the forward model until now. (C_B3 is trained at
        # the same exit plane, so the same back-drift applies.)
        self.handoff_back_drift_m = float(setup.spec["meta"]["tdc_length_m"])
        # Stage G (MFFF output plane, docs/stageG_log.md): a bundle whose norm says treaty_point MFFF emits at MFFF, and
        # the MFFF -> XTCAVF-exit stretch (Q5FF / Q4FF / Q3FF, four thin FF correctors; xtcav_segment.mfff) is tracked
        # here before the back-drift. Its knobs are per-model physical settings ff_base (FF_KNOBS order, kG / kG.m) plus
        # fitted pulls ff_pull in units of ff_sigma (ridge prior: ff_chi2). XTCAVF bundles: off, nothing changes.
        self.mfff = setup.norm.get("treaty_point") == "MFFF"
        if self.mfff:
            from xtcav_segment.mfff import FF_KNOBS
            from xtcav_segment.segment import load_spec, spec_path
            self.ff_keys = FF_KNOBS
            self.ff_spec = load_spec(spec_path("mfff_xtcavf"))
            self.register_buffer("ff_base", torch.tensor([self.ff_spec["meta"]["knob_maps"][k]["golden_kG"]
                                                          for k in FF_KNOBS], dtype=torch.float64))
            self.register_buffer("ff_sigma", torch.ones(len(FF_KNOBS), dtype=torch.float64))
            self.ff_pull = torch.nn.Parameter(torch.zeros(len(FF_KNOBS), dtype=torch.float64))

    def set_ff(self, base: dict, sigma: dict) -> None:
        """Stage G: this model's FF settings (physical) and prior widths, {FF_KNOBS key: value}."""
        assert self.mfff, "set_ff needs an MFFF bundle"
        with torch.no_grad():
            self.ff_base.copy_(torch.tensor([float(base[k]) for k in self.ff_keys], dtype=torch.float64))
            self.ff_sigma.copy_(torch.tensor([float(sigma[k]) for k in self.ff_keys], dtype=torch.float64))

    def ff_pulls(self) -> torch.Tensor:
        """Stage G: the FF settings' pulls [prior sigma]: ff_pull, or b * tanh(ff_pull / b) for the settings with
        a finite hard bound b = ff_bound[j] (set_ff_bound)."""
        b = getattr(self, "ff_bound", None)
        if b is None:
            return self.ff_pull
        fin = torch.isfinite(b)
        bb = torch.where(fin, b, torch.ones_like(b))
        return torch.where(fin, bb * torch.tanh(self.ff_pull / bb), self.ff_pull)

    def set_ff_bound(self, bound: dict) -> None:
        """Hard bounds [prior sigma] on some FF settings, {FF_KNOBS key: bound}; the others stay unbounded."""
        self.ff_bound = torch.tensor([float(bound.get(k, float("inf"))) for k in self.ff_keys], dtype=torch.float64,
                                     device=self.ff_pull.device)

    def ff_values(self) -> torch.Tensor:
        """Stage G: the FF settings as applied (physical, FF_KNOBS order)."""
        return self.ff_base + self.ff_sigma * self.ff_pulls()

    def ff_chi2(self) -> torch.Tensor:
        """Stage G: ridge prior of the FF settings (0 for XTCAVF bundles)."""
        if not getattr(self, "mfff", False):
            return torch.zeros((), dtype=torch.float64, device=self.base.device)
        return self.ff_pulls().pow(2).sum()

    def attach_session_knobs(self, mask) -> None:
        """Stage E multi-session fits: knobs where `mask` (bool over the fitted knobs) is True take
        this model's own raw value (delta_sess_raw) instead of delta_raw, which several session
        models may share (the same Parameter object assigned to each)."""
        m = torch.as_tensor(mask, dtype=torch.bool, device=self.delta_raw.device)
        self.register_buffer("sess_mask", m)
        self.delta_sess_raw = torch.nn.Parameter(torch.zeros_like(self.delta_raw))

    def veff_fraction(self) -> torch.Tensor:
        """Fractional TCAV voltage offset: veff_frac, or veff_bound * tanh(veff_frac) when a hard bound is set."""
        return self.veff_frac if self.veff_bound is None else self.veff_bound * torch.tanh(self.veff_frac)

    def l2_gain_minus1(self) -> torch.Tensor:
        """Scan gain - 1: the prior centre (l2_gain_centre_m1, 0 unless set) plus l2_gain_m1, or plus
        b * tanh(l2_gain_m1 / b) when the hard bound b = l2_gain_bound is set."""
        b = self.l2_gain_bound
        return self.l2_gain_centre_m1 + (self.l2_gain_m1 if b is None else b * torch.tanh(self.l2_gain_m1 / b))

    def _session_offset(self, raw: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
        """A session offset: the parameter itself, or held within mu +- session_bound * sigma (tanh about mu)."""
        if self.session_bound is None:
            return raw
        b = self.session_bound * sigma
        return mu + b * torch.tanh((raw - mu) / b)

    def l1_session(self) -> torch.Tensor | None:
        raw = getattr(self, "l1_session_deg", None)
        return None if raw is None else self._session_offset(raw, self.l1_session_mu, self.l1_session_sigma)

    def l2_session(self) -> torch.Tensor | None:
        raw = getattr(self, "l2_session_deg", None)
        return None if raw is None else self._session_offset(raw, self.l2_session_mu, self.l2_session_sigma)

    def attach_l1_session(self, sigma_deg: float, mu_deg: float = 0.0) -> None:
        """Stage E: one fitted L1 offset [deg] common to all rows (a session's L1 readback offset), on
        top of the per-run shifts; prior N(mu, sigma) (the caller adds the prior), started at mu."""
        self.l1_session_deg = torch.nn.Parameter(torch.full((), float(mu_deg), dtype=torch.float64,
                                                            device=self.delta_raw.device))
        self.l1_session_sigma, self.l1_session_mu = float(sigma_deg), float(mu_deg)

    def attach_l1_episodes(self, episode_of_run, nominal_minus_anchor_deg, lock_time_h, resid_sigma_deg: float,
                           drift_mu_deg_h: float, drift_sigma_deg_h: float) -> None:
        """Stage G (Ryan 11-09): L1 per BC11-BLEN episode instead of per run. The BLEN feedback holds the BC11
        compression from the lock on, so every run of an episode has the same beam-relative L1:
            L1(run) = anchor(run) + [nominal(ep) - anchor(run)] + resid(ep) + drift * t_lock(ep)  (+ session offset)
        i.e. the episode's logbook setting, a small per-episode residual (prior N(0, resid_sigma)) and a slow drift
        of the setting-to-beam offset since the session start (prior N(drift_mu, drift_sigma) [deg/h]; drift_sigma 0 =
        free, started at drift_mu). Per-run
        arrays (episode index, nominal - anchor [deg], lock time [h]) in the run order of run_idx; replaces the
        per-run shifts (l1_shift_deg is frozen and unused)."""
        dev = self.delta_raw.device
        ep = torch.as_tensor(episode_of_run, dtype=torch.long, device=dev)
        self.register_buffer("l1_ep_idx", ep)
        self.register_buffer("l1_ep_base_deg", torch.as_tensor(nominal_minus_anchor_deg, dtype=torch.float64, device=dev))
        self.register_buffer("l1_ep_t_h", torch.as_tensor(lock_time_h, dtype=torch.float64, device=dev))
        self.l1_ep_resid_deg = torch.nn.Parameter(torch.zeros(int(ep.max()) + 1, dtype=torch.float64, device=dev))
        self.l1_drift_deg_h = torch.nn.Parameter(torch.full((), float(drift_mu_deg_h), dtype=torch.float64, device=dev))
        self.l1_ep_resid_sigma, self.l1_drift_mu, self.l1_drift_sigma = (float(resid_sigma_deg), float(drift_mu_deg_h),
                                                                         float(drift_sigma_deg_h))
        with torch.no_grad():
            self.l1_shift_deg.zero_()
        self.l1_shift_deg.requires_grad_(False)

    def l1_run_shift_deg(self) -> torch.Tensor:
        """Per-run L1 shift from the anchor [deg], without the session offset: the episode model's, or l1_shift_deg."""
        if getattr(self, "l1_ep_idx", None) is None:
            return self.l1_shift_deg
        return self.l1_ep_base_deg + self.l1_ep_resid_deg[self.l1_ep_idx] + self.l1_drift_deg_h * self.l1_ep_t_h

    def l1_episode_chi2(self) -> torch.Tensor:
        """Prior of the episode model (0 without it), in the knob-ridge units (the caller multiplies by lambda)."""
        if getattr(self, "l1_ep_idx", None) is None:
            return torch.zeros((), dtype=torch.float64, device=self.delta_raw.device)
        chi2 = ((self.l1_ep_resid_deg / self.l1_ep_resid_sigma) ** 2).sum()
        if self.l1_drift_sigma > 0:
            chi2 = chi2 + ((self.l1_drift_deg_h - self.l1_drift_mu) / self.l1_drift_sigma) ** 2
        return chi2

    def attach_l2_session(self, mu_deg: float, sigma_deg: float) -> None:
        """Stage F 3(b): one fitted L2 offset [deg] common to all rows of a session, on top of the per-run
        shifts (E331: the machine's drive compresses ~6 deg of L2 earlier than the model relative to the D-W
        crossing, so the BLEN-plateau anchor is off by ~+6 deg); prior N(mu, sigma), started at mu."""
        self.l2_session_deg = torch.nn.Parameter(torch.full((), float(mu_deg), dtype=torch.float64,
                                                            device=self.delta_raw.device))
        self.l2_session_sigma, self.l2_session_mu = float(sigma_deg), float(mu_deg)

    def bounded(self, raw: torch.Tensor) -> torch.Tensor:
        """Raw knob parameters -> normalized deltas inside the box (the delta_norm transform)."""
        t = torch.tanh(raw)
        lo = getattr(self.s, "bound_lo", None)
        if lo is None:
            return self.s.bound_norm * t
        return torch.where(t >= 0, t * self.s.bound_hi, t * lo)

    @property
    def delta_norm(self) -> torch.Tensor:
        raw = self.delta_raw
        if getattr(self, "sess_mask", None) is not None:
            raw = torch.where(self.sess_mask, self.delta_sess_raw, self.delta_raw)
        t = torch.tanh(raw)
        lo = getattr(self.s, "bound_lo", None)
        if lo is None:  # symmetric bound (Stage C/D)
            return self.s.bound_norm * t
        # Stage D2: per-knob [-lo, +hi] so u = base + δ spans exactly the box
        # (drive_fraction's baseline is u=0.643; a symmetric bound clamped at u=1
        # with zero gradient and never reached its lower edge — port review #4)
        return torch.where(t >= 0, t * self.s.bound_hi, t * lo)

    def _per_row(self, shift: torch.Tensor) -> torch.Tensor:
        """A shift parameter as applied to the base rows: a scalar itself, or each row's
        run entry (Stage D3, run_idx)."""
        return shift if shift.dim() == 0 else shift[self.run_idx]

    def knobs(self, base: torch.Tensor | None = None) -> torch.Tensor:
        k = (self.base if base is None else base).clone().to(torch.float32)
        assert self.run_idx is None or k.shape[0] == self.run_idx.shape[0]
        d = self.delta_norm.to(torch.float32)
        k[:, self.s.knob_index] = (k[:, self.s.knob_index] + d).clamp(0.0, 1.0)
        l2_sess = self.l2_session()
        if self.l2_shift_deg.requires_grad or bool((self.l2_shift_deg != 0.0).any()) or l2_sess is not None:
            l2 = self._per_row(self.l2_shift_deg)
            if l2_sess is not None:
                l2 = l2 + l2_sess
            k[:, self._l2_col] = (k[:, self._l2_col]
                                  + (l2 / self._l2_span_deg).to(torch.float32)).clamp(0.0, 1.0)
        if (getattr(self, "l1_ep_idx", None) is not None or self.l1_shift_deg.requires_grad
                or bool((self.l1_shift_deg != 0.0).any())):
            l1 = self._per_row(self.l1_run_shift_deg())
            if getattr(self, "l1_session_deg", None) is not None:
                l1 = l1 + self.l1_session()
            k[:, self._l1_col] = (k[:, self._l1_col]
                                  + (l1 / self._l1_span_deg).to(torch.float32)).clamp(0.0, 1.0)
        if self.scan_deg is not None:
            k[:, self._l2_col] = (k[:, self._l2_col]
                                  + (self._per_row(self.l2_gain_minus1()) * self.scan_deg / self._l2_span_deg
                                     ).to(torch.float32)).clamp(0.0, 1.0)
        return k

    # ---- beam latent ---------------------------------------------------------
    def _latent(self, knobs: torch.Tensor, k: int, rows: list | None) -> torch.Tensor | None:
        """(B, dl) latent for bunch k at these (row-selected) knobs, or None."""
        mode = self.latent_mode
        if mode is None:
            return None
        if mode == "mean":
            return self.s.flow.latent_prior_params(knobs, k)[0]
        s = (self.s0[k] + self.s_sig[k] * self.s_lat[k]).unsqueeze(0).expand(knobs.shape[0], -1)
        if mode == "shared_resid":
            r = self.s_resid[k] if rows is None else self.s_resid[k][rows]
            s = s + self.s_sig[k] * r
        return s.to(knobs)

    def latent_chi2(self) -> torch.Tensor:
        """−2 log p(s|knobs) up to a constant, in the knob ridge's χ² units (the
        caller multiplies by λ): for 'shared', the mean over scan steps of
        Σ_d [(s_d − μ_d)²/σ_d² + log σ_d²] under each step's knob-conditioned
        prior (the log-variance term depends on the knobs, so it stays — port
        review #5); for 'shared_resid' the same on s + r_i, plus
        Σ_i Σ_d (σ̄ r_id)²/(τ σ_id)² (each residual is its own parameter).
        Zero for 'mean' / no latent."""
        z = torch.zeros((), dtype=torch.float64, device=self.base.device)
        if self.latent_mode not in ("shared", "shared_resid"):
            return z
        knobs = self.knobs()
        for k in (0, 1):
            mp, lp = self.s.flow.latent_prior_params(knobs, k)
            mp, var = mp.double(), torch.exp(lp.double())
            s = self._latent(knobs, k, None).double()
            z = z + ((s - mp) ** 2 / var + lp.double()).sum(-1).mean()
            if self.latent_mode == "shared_resid":
                r = self.s_sig[k] * self.s_resid[k]
                z = z + (r ** 2 / (self.resid_tau ** 2 * var)).sum()
        return z

    def latent_state(self) -> dict:
        if self.latent_mode not in ("shared", "shared_resid"):
            return {}
        with torch.no_grad():
            knobs = self.knobs()
            out = {}
            for k, name in ((0, "drive"), (1, "witness")):
                mp, lp = self.s.flow.latent_prior_params(knobs, k)
                s = self._latent(knobs, k, None)
                pull = ((s - mp) / torch.exp(0.5 * lp)).double()
                out[name] = {"s": (self.s0[k] + self.s_sig[k] * self.s_lat[k]).tolist(),
                             "s_lat_sigma_units": self.s_lat[k].tolist(),
                             "pull_rms_over_steps": pull.pow(2).mean(0).sqrt().tolist(),
                             "chi2_mean": float(pull.pow(2).sum(-1).mean())}
                if self.latent_mode == "shared_resid":
                    out[name]["resid_rms_sigma_units"] = float(self.s_resid[k].pow(2).mean().sqrt())
            return out

    # ---- forward ---------------------------------------------------------------
    def _beam(self, knobs: torch.Tensor, rows: list | None):
        """flow -> back-drifted cheetah beam at the XTCAVF entrance, plus the
        per-particle charges (B, n) of each bunch."""
        s = self.s
        B = knobs.shape[0]
        kw = [{} if self.latent_mode is None else {"s": self._latent(knobs, k, rows)}
              for k in (0, 1)]
        drive = s.flow.sample_bunch(knobs, 0, self.n, z=self.zd.to(knobs), **kw[0]).double()
        witness = s.flow.sample_bunch(knobs, 1, self.n, z=self.zw.to(knobs), **kw[1]).double()
        drive = scale_bunch(drive, self.log_sdelta, self.log_ex)
        witness = scale_bunch(witness, self.log_sdelta, self.log_ex)
        _, t_d, t_w = s.flow.feasibility(knobs)
        t_d, t_w = t_d.double(), t_w.double()
        for i, (q, k1b) in enumerate(zip(self._quads, self._k1_base)):
            q.k1 = k1b * (1.0 + self.dtr[i])
        if self._per_sample:
            q_d, q_w = s.charges(knobs.double())
            q_d, q_w = q_d.double() * 1e-9, q_w.double() * 1e-9
        else:
            q_d, q_w = self.q_full
        qd = (t_d * q_d / self.n).unsqueeze(-1).expand(B, self.n)
        qw = (t_w * q_w / self.n).unsqueeze(-1).expand(B, self.n)
        cloud = torch.cat([drive, witness], dim=1)
        q = torch.cat([qd, qw], dim=1)
        beam = cloud_to_beam(cloud, self.E_ref, q, device=knobs.device)
        if self.mfff:                                        # Stage G: MFFF -> XTCAVF exit through the FF stretch
            from xtcav_segment.mfff import ff_segment
            beam = ff_segment(self.ff_spec, dict(zip(self.ff_keys, self.ff_values())), +1,
                              device=knobs.device).track(beam)
            # the campaigns save every plane's beam with its charge-weighted mean z at 0 (the frame the XTCAVF pipeline
            # and the TCAV phase reference assume); the stretch's path length moves the mean by up to ~6 um: re-centre
            import cheetah
            p, qc = beam.particles, beam.particle_charges
            tau = p[..., 4] - (p[..., 4] * qc).sum(-1, keepdim=True) / qc.sum(-1, keepdim=True)
            p = torch.cat([p[..., :4], tau.unsqueeze(-1), p[..., 5:]], dim=-1)           # no in-place (autograd)
            beam = cheetah.ParticleBeam(particles=p, energy=beam.energy, particle_charges=qc,
                                        survival_probabilities=beam.survival_probabilities, s=beam.s, species=beam.species)
        beam = back_drift(beam, self.handoff_back_drift_m)  # exit -> entrance
        return beam, qd, qw

    def _track(self, beam, sign: float, phi_deg: float):
        """Track at TDC sign×V, phase phi_deg."""
        v = sign * self.v_nominal * (1.0 + self.veff_fraction())
        if sign:
            j = 0 if sign > 0 else 1
            v = v * self.sign_v_ratio[j] * (1.0 + self.sign_v_bound * torch.tanh(self.sign_v_frac[j]))
        self._tdc.voltage = v
        self._tdc.phase = torch.tensor(phi_deg / 360.0, dtype=torch.float64,
                                       device=self.base.device)
        return self.s.segment.track(beam)

    def _frame_xy0(self, beam, qd, qw):
        """beam_frame: centre (x0, y0), each (B, 1), of a step's render frame = the TCAV-off
        image's charge centroid (detached); None without beam_frame."""
        if not self.beam_frame:
            return None
        out = self._track(beam, 0.0, 0.0)
        q = torch.cat([qd, qw], dim=1)
        return _weighted_mean(out.x, q).detach(), _weighted_mean(out.y, q).detach()

    def _render(self, beam, qd, qw, sign: float, phi_deg: float, xy0=None, out=None) -> torch.Tensor:
        """Track at TDC sign×V, phase phi_deg (or take the tracked beam out); render (B, ny, nx)
        un-anchored when image_anchor (anchoring is applied after any row correction). With
        beam_frame the larger frame is centred on xy0 (_frame_xy0; None = this image's own centroid)."""
        out = self._track(beam, sign, phi_deg) if out is None else out
        x, y, grid = out.x, out.y, self.s.grid
        if self.beam_frame:
            if xy0 is None:
                q = torch.cat([qd, qw], dim=1)
                xy0 = _weighted_mean(x, q).detach(), _weighted_mean(y, q).detach()
            x, y, grid = x - xy0[0], y - xy0[1], self._frame_grid
        nd = self.n
        img = render_two_bunch((x[:, :nd], y[:, :nd]),
                               (x[:, nd:], y[:, nd:]),
                               qd, qw, grid,
                               anchor="none" if self.image_anchor else self.anchor,
                               y_scale=torch.exp(self.log_nu_y))
        return img

    def _blur(self, img: torch.Tensor, sign: float) -> torch.Tensor:
        """The fitted screen resolution (fit_blur), applied AFTER the model-side row correction:
        off_row_shifts keeps fitting the unblurred off image (a per-row Gaussian centre barely
        moves under blur, and blurred faint rows made those fits degenerate)."""
        if not self.fit_blur:
            return img
        v = (self.blur_prior_px * self.blur_u[0 if sign else 1]) ** 2
        return gaussian_blur_fft(img, v[0], v[1])

    def blur_sigma_px(self) -> torch.Tensor:
        """(2, 2) fitted resolution σ [px]: rows (streaked, off), columns (energy, time/x)."""
        return self.blur_prior_px * self.blur_u.abs()

    def blur_chi2(self) -> torch.Tensor:
        if not self.fit_blur:
            return torch.zeros((), dtype=torch.float64, device=self.blur_u.device)
        return (self.blur_u ** 2).sum()

    def _anchor(self, img: torch.Tensor) -> torch.Tensor:
        if not self.image_anchor:
            return img
        # the zero-padded shift can push charge off-frame, so restore unit sum
        # to match the target convention (audit #10)
        img = com_center_image(img)
        if self.beam_frame:                               # analysis grid out of the frame centre
            g, (H, W) = self.s.grid, img.shape[-2:]
            r0, c0 = (H - g.ny) // 2, (W - g.nx) // 2
            img = img[..., r0:r0 + g.ny, c0:c0 + g.nx]
        return img / img.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-30)

    def _row_shifts(self, off: torch.Tensor, rows: list | None) -> torch.Tensor:
        """off_row_shifts on the rows that carry the row correction (all without row_center_rows);
        zero shift on the others."""
        if self.row_center_rows is None:
            return off_row_shifts(off)
        m = self.row_center_rows if rows is None else self.row_center_rows[rows]
        out = off.new_zeros(off.shape[:-1])
        if bool(m.any()):
            idx = torch.nonzero(m).squeeze(-1)
            out = out.index_copy(0, idx, off_row_shifts(off[idx]))
        return out

    def forward(self, rows: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """rows: optional step-row indices into base — used by run_fit_chunked
        to bound the autograd graph (66-image full-batch OOMs at 80 GB)."""
        knobs = self.knobs()
        if rows is not None:
            knobs = knobs[rows]
        beam, qd, qw = self._beam(knobs, rows)
        xy0 = self._frame_xy0(beam, qd, qw)
        shifts = (self._row_shifts(self._render(beam, qd, qw, 0.0, 0.0, xy0), rows)
                  if self.row_center else None)
        phis = self.phi_ensemble if self.phi_ensemble else [self.phi * 360.0]
        images, splits = [], []
        for sign in (+1.0, -1.0):
            acc = None
            for phi_deg in phis:
                img = self._render(beam, qd, qw, sign, phi_deg, xy0)
                if shifts is not None:
                    img = shift_rows(img, shifts)
                # anchor per phi-member THEN average (mirrors per-shot
                # anchoring before averaging on the target side)
                img = self._anchor(self._blur(img, sign))
                acc = img if acc is None else acc + img
            img_mean = acc / len(phis)
            images.append(img_mean)
            # SAME-ESTIMATOR split (audit #5): measured off the rendered image
            # exactly as the target is, hence sign-dependent. The old flow
            # drive-charge fraction was sign-invariant and unsatisfiable.
            splits.append(image_zlobe_split(img_mean))
        return torch.stack(images), torch.stack(splits)  # (2,B,ny,nx), (2,B)

    def forward_full(self, rows: list | None = None, sep_cal_scaled: float | None = None):
        """Streaked (both signs) AND TCAV-off images from ONE flow sample —
        the off channel shares this chunk's conditioning rows (base_off must
        equal base), so resampling the flow for it (forward_off) doubles the
        dominant cost for nothing. Returns (imgs (2,B,ny,nx), splits (2,B),
        off (B,ny,nx)); with sep_cal_scaled [screen um per bunch um] also the
        streaked images' energy-gated drive-witness separation (2,B) [bunch um]
        (energy_gated_separation, smoothing 2 px plus the fitted energy blur)."""
        assert self.base_off is not None
        knobs = self.knobs()
        if rows is not None:
            knobs = knobs[rows]
        beam, qd, qw = self._beam(knobs, rows)
        xy0 = self._frame_xy0(beam, qd, qw)
        tracked = [self._track(beam, sign, self.phi * 360.0) for sign in (+1.0, -1.0, 0.0)]
        raw = [self._render(beam, qd, qw, sign, self.phi * 360.0, xy0, out=o)
               for sign, o in zip((+1.0, -1.0, 0.0), tracked)]
        sep = None
        if sep_cal_scaled is not None:
            sm = float(np.hypot(2.0, float(self.blur_sigma_px()[0, 0].detach()) if self.fit_blur else 0.0))
            q = torch.cat([qd, qw], dim=1)
            sep = torch.stack([energy_gated_separation(o.x, o.y * torch.exp(self.log_nu_y), q, self.n, sm,
                                                       self.s.grid.pixel_m, sep_cal_scaled)[0]
                               for o in tracked[:2]])
        if self.row_center:
            shifts = self._row_shifts(raw[2], rows)
            raw = [shift_rows(r, shifts) for r in raw]
        outs = [self._anchor(self._blur(r, sign)) for r, sign in zip(raw, (1.0, -1.0, 0.0))]
        # same-estimator, sign-dependent split (audit #5)
        splits = torch.stack([image_zlobe_split(outs[0]), image_zlobe_split(outs[1])])
        if sep is not None:
            return torch.stack(outs[:2]), splits, outs[2], sep
        return (torch.stack(outs[:2]), splits, outs[2])

    def forward_off(self, rows: list | None = None) -> torch.Tensor:
        """TCAV-off loss channel: images at base_off conditioning, V=0.
        Returns (W, ny, nx), COM-centered when image_anchor is set."""
        assert self.base_off is not None, "construct with base_off_norm to use the off channel"
        knobs = self.knobs(base=self.base_off)
        if rows is not None:
            knobs = knobs[rows]
        beam, qd, qw = self._beam(knobs, rows)
        img = self._render(beam, qd, qw, 0.0, self.phi * 360.0)
        if self.row_center:
            img = shift_rows(img, self._row_shifts(img, rows))
        return self._anchor(self._blur(img, 0.0))


def map_loss(model: ForwardModel, targets: torch.Tensor, target_splits: torch.Tensor,
             lam: float, w_q: float = 0.1, mask: torch.Tensor | None = None,
             step_weights: torch.Tensor | None = None,
             targets_off: torch.Tensor | None = None, w_off: float = 0.0,
             prior: str = "ridge", student_nu: float = 4.0,
             l2ref_sigma_deg: float = 0.3, nu_y_sigma_ln: float | None = None,
             sdelta_sigma_ln: float | None = None,
             ex_sigma_ln: float | None = None,
             dtr_sigma_frac: float | None = None,
             l1ref_sigma_deg: float = 0.5, lam_cal: float | None = None) -> dict:
    imgs, splits = model()
    diff = (imgs - targets).abs()
    if mask is not None:
        diff = diff * mask
    per_img = diff.sum(dim=(-2, -1))  # (2,B) TV distances (unit-sum images)
    if step_weights is not None:
        per_img = per_img * step_weights
    l_img = per_img.mean()
    l_split = (splits - target_splits).abs().mean()
    pulls = model.delta_norm / model.s.sigma_norm
    if prior == "ridge":
        l_prior = (pulls ** 2).sum()
    elif prior == "student_t":  # heavy tails: ridge-like for small pulls, slab for real faults
        l_prior = ((student_nu + 1.0) / 2.0
                   * torch.log1p(pulls ** 2 / student_nu)).sum() * 2.0
    else:
        raise ValueError(prior)
    if lam_cal is None:
        l_nuis = _nuisance_prior(model, l2ref_sigma_deg, nu_y_sigma_ln,
                                 sdelta_sigma_ln, ex_sigma_ln, dtr_sigma_frac,
                                 l1ref_sigma_deg)
        pen = lam * (l_prior + l_nuis)
    else:  # see run_fit_chunked
        pen = lam * (l_prior + _nuisance_prior(model, l2ref_sigma_deg, None, sdelta_sigma_ln,
                                               ex_sigma_ln, None, l1ref_sigma_deg))
        pen = pen + lam_cal * _nuisance_prior(model, 0.0, nu_y_sigma_ln, None, None,
                                              dtr_sigma_frac, l1ref_sigma_deg, latent=False)
    pen = pen + (lam if lam_cal is None else lam_cal) * model.blur_chi2()
    total = l_img + w_q * l_split + pen
    l_off = torch.zeros((), dtype=imgs.dtype, device=imgs.device)
    if targets_off is not None and w_off > 0:
        off = model.forward_off()
        l_off = (off - targets_off).abs().sum(dim=(-2, -1)).mean()
        total = total + w_off * l_off
    return {"total": total, "img": l_img.detach(), "split": l_split.detach(),
            "prior": l_prior.detach(), "off": l_off.detach()}


def run_fit(model: ForwardModel, targets, target_splits, lam, iters=150, lr=0.03,
            w_q=0.1, verbose=False, **loss_kwargs):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters,
                                                       eta_min=lr * 0.05)
    hist = []
    for i in range(iters):
        opt.zero_grad()
        parts = map_loss(model, targets, target_splits, lam, w_q, **loss_kwargs)
        parts["total"].backward()
        opt.step()
        sched.step()
        hist.append(float(parts["total"]))
        if verbose and i % 25 == 0:
            print(f"  it {i:4d}: total {hist[-1]:.5e} img {float(parts['img']):.5e}")
    with torch.no_grad():
        pulls = (model.delta_norm / model.s.sigma_norm).cpu().numpy()
        span = np.array([model.s.norm["knob_high"][j] - model.s.norm["knob_low"][j]
                         for j in model.s.knob_index])
        delta_phys = model.delta_norm.cpu().numpy() * span
    return {"loss_history": hist,
            "delta_phys": dict(zip(model.s.fit_knobs, map(float, delta_phys))),
            "pulls": dict(zip(model.s.fit_knobs, map(float, pulls))),
            "dtr": model.dtr.detach().cpu().tolist(),
            "nu_y": float(torch.exp(model.log_nu_y)),
            "sdelta": float(torch.exp(model.log_sdelta)),
            "ex": float(torch.exp(model.log_ex)),
            "veff": float(model.v_nominal * (1.0 + model.veff_fraction())),
            **_stage_d2_state(model)}


def _stage_d2_state(model) -> dict:
    """Stage-D2 result fields: the L1 shift, the latent state, and the
    box-wall diagnostics of every fitted knob (u_final = its normalized value,
    min/max over scan rows, after the clamp; tanh_sat = |tanh(raw)| — the
    fraction of the δ bound in use)."""
    with torch.no_grad():
        k = model.knobs()
        u = k[:, model.s.knob_index]
        tsat = torch.tanh(model.delta_raw).abs()
    names = model.s.fit_knobs
    u_ph = {c: [float(k[:, j].min()), float(k[:, j].max())]
            for c, j in (("L1PhaseSet", model._l1_col), ("L2PhaseSet", model._l2_col))}
    eps = 5e-3
    walls = [n for i, n in enumerate(names)
             if float(tsat[i]) > 0.95 or float(u[:, i].min()) <= eps or float(u[:, i].max()) >= 1 - eps]
    walls += [c for c, (a, b) in u_ph.items() if a <= eps or b >= 1 - eps]
    with torch.no_grad():
        blur = model.blur_sigma_px().cpu().numpy()
    l1 = model.l1_shift_deg.detach()
    return {"l1_shift_deg": float(l1) if l1.dim() == 0 else l1.cpu().tolist(),
            "l2_gain": (1.0 + float(model.l2_gain_minus1()) if model.l2_gain_m1.dim() == 0
                        else (1.0 + model.l2_gain_minus1().detach()).cpu().tolist()),
            "blur_px": ({"streak_energy": float(blur[0, 0]), "streak_time": float(blur[0, 1]),
                         "off_energy": float(blur[1, 0]), "off_x": float(blur[1, 1])}
                        if model.fit_blur else None),
            "latent": model.latent_state(),
            "u_final": {n: [float(u[:, i].min()), float(u[:, i].max())]
                        for i, n in enumerate(names)},
            "u_phases": u_ph,
            "tanh_sat": dict(zip(names, map(float, tsat))),
            "walls": walls}


def _nuisance_prior(model, l2ref_sigma_deg=0.3, nu_y_sigma_ln=None,
                    sdelta_sigma_ln=None, ex_sigma_ln=None,
                    dtr_sigma_frac=None, l1ref_sigma_deg=0.5, latent=True):
    """Nuisance priors in the SAME χ²-style units as the knob ridge; the caller
    multiplies the whole thing by λ (see run_fit_chunked / map_loss).

    v2 made these unit-weight, reasoning that λ-scaling would "loosen a tight
    σ=3% ν_y prior to σ/√λ ≈ 55%". That was wrong: the KNOB ridge is λ-scaled
    too, so λ sets the global data-vs-prior tradeoff, and pulling the nuisances
    out of it made them 1/λ ≈ 100x stronger than any knob prior. Consequence
    (v3, caught by the D0.2 control): every nuisance froze at its prior — σ_δ
    1.018, ν_y 1.0003, L2_ref −0.003° of a 0.3° prior, δ_tr ~1e-5 of a 0.5%
    prior, identical across all 8 restarts — and the pre-registered σ_δ recovery
    test returned 1.04 for a truth of 2.0. Under λ these σ's mean what they
    should: a deviation of σ costs exactly as much as a knob at 1σ_j."""
    l = torch.zeros((), dtype=torch.float64, device=model.base.device)
    if latent:  # latent=False: the calibration-only terms (ν_y, δ_tr, σ_δ, ε_x)
        if model.l2_shift_deg.requires_grad:  # .sum(): one entry per run in Stage D3
            l = l + ((model.l2_shift_deg / l2ref_sigma_deg) ** 2).sum()
        if model.l1_shift_deg.requires_grad:
            l = l + ((model.l1_shift_deg / l1ref_sigma_deg) ** 2).sum()
        if hasattr(model, "l1_episode_chi2"):      # Stage G episode L1 (0 without it)
            l = l + model.l1_episode_chi2()
        if model.l2_gain_m1.requires_grad:
            l = l + (((model.l2_gain_minus1() - model.l2_gain_centre_m1) / model.l2_gain_sigma) ** 2).sum()
        # beam latent (Stage D2): the model's own p(s|knobs), same χ² units
        l = l + model.latent_chi2()
    if nu_y_sigma_ln is not None:
        l = l + ((model.log_nu_y - getattr(model, "log_nu_y_centre", 0.0)) / nu_y_sigma_ln) ** 2
    if sdelta_sigma_ln is not None and model.log_sdelta.requires_grad:
        l = l + (model.log_sdelta / sdelta_sigma_ln) ** 2
    if ex_sigma_ln is not None and model.log_ex.requires_grad:
        l = l + (model.log_ex / ex_sigma_ln) ** 2
    if dtr_sigma_frac is not None:
        # δ_tr was the ONE unregularized DOF. Harmless under v1's 264 µm blur
        # (quads had no leverage, dtr stayed <0.1%), but at the 1-px kernel it
        # is a free 3-DOF width knob — and Q2/Q1/Q0FF are the same magnet class
        # as Q5/Q4/Q3FF, whose σ_j is 0.5% of setting. Same prior, same units.
        l = l + ((model.dtr / dtr_sigma_frac) ** 2).sum()
    return l


def run_fit_chunked(model: ForwardModel, targets, target_splits, lam,
                    iters=150, lr=0.03, w_q=0.1, chunk=8,
                    mask=None, step_weights=None, targets_off=None, w_off=0.0,
                    prior="ridge", student_nu=4.0, l2ref_sigma_deg=0.3,
                    nu_y_sigma_ln=None, sdelta_sigma_ln=None, ex_sigma_ln=None,
                    dtr_sigma_frac=None, off_step_weights=None, verbose=False,
                    l1ref_sigma_deg=0.5, lam_cal=None, subset_frac=None, subset_seed=0,
                    subset_tail=0.0):
    """run_fit with gradient accumulation over step chunks (Stage D: the 66-image
    + off-channel graph OOMs an 80 GB GPU in one backward; per-chunk backwards
    keep peak memory ~ chunk/B of the full graph). Loss identical to map_loss:
    per-image TVs enter a weighted MEAN over all 2B images (chunk losses are
    scaled by chunk_len/B before backward), the split term likewise, the off
    term a mean over W off images, priors added once.

    subset_frac: each iteration uses a random subset of that fraction of the steps (seeded by
    subset_seed), with the image, split and (combined) off means taken over the subset, so the
    loss is an unbiased estimate of the full one. None = every step every iteration. subset_tail:
    the last fraction of the iterations uses every step again (lets the fit settle at low lr)."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters,
                                                       eta_min=lr * 0.05)
    B = model.base.shape[0]
    W = model.base_off.shape[0] if (targets_off is not None and w_off > 0) else 0
    hist = []
    rng = np.random.default_rng(subset_seed)
    for i in range(iters):
        opt.zero_grad()
        tot = 0.0
        combined = W == B  # off channel rides the SAME flow sample (forward_full)
        sub = subset_frac and i < iters * (1.0 - subset_tail)
        sel = np.sort(rng.permutation(B)[:max(1, int(round(subset_frac * B)))]) if sub else np.arange(B)
        nb = len(sel)
        for lo in range(0, nb, chunk):
            rows = sel[lo:lo + chunk].tolist()
            if combined:
                imgs, splits, off = model.forward_full(rows=rows)
            else:
                imgs, splits = model(rows=rows)
            diff = (imgs - targets[:, rows]).abs()
            if mask is not None:
                diff = diff * mask
            per_img = diff.sum(dim=(-2, -1))
            if step_weights is not None:
                per_img = per_img * step_weights[:, rows]
            l = per_img.sum() / (2 * nb)
            d_split = (splits - target_splits[:, rows]).abs()
            if step_weights is not None:  # a zero-weight step (held out / no target) is out
                d_split = d_split * (step_weights[:, rows] > 0)
            l = l + w_q * d_split.sum() / (2 * nb)
            if combined:
                d_off = (off - targets_off[rows]).abs().sum(dim=(-2, -1))
                if off_step_weights is not None:
                    d_off = d_off * off_step_weights[rows]
                l = l + w_off * d_off.sum() / nb
            l.backward()
            tot += float(l)
        if not combined:
            for lo in range(0, W, chunk):
                rows = list(range(lo, min(lo + chunk, W)))
                off = model.forward_off(rows=rows)
                d_off = (off - targets_off[rows]).abs().sum(dim=(-2, -1))
                if off_step_weights is not None:
                    d_off = d_off * off_step_weights[rows]
                l = w_off * d_off.sum() / W
                l.backward()
                tot += float(l)
        pulls = model.delta_norm / model.s.sigma_norm
        if prior == "ridge":
            l_prior = (pulls ** 2).sum()
        elif prior == "student_t":
            l_prior = ((student_nu + 1.0) / 2.0
                       * torch.log1p(pulls ** 2 / student_nu)).sum() * 2.0
        else:
            raise ValueError(prior)
        if lam_cal is None:
            l_nuis = _nuisance_prior(model, l2ref_sigma_deg, nu_y_sigma_ln,
                                     sdelta_sigma_ln, ex_sigma_ln, dtr_sigma_frac,
                                     l1ref_sigma_deg)
            pen = lam * (l_prior + l_nuis)
        else:
            # Stage D2 reachability: the weak ridge λ applies to the CNF's own
            # inputs (knobs, latent, L1/L2 shifts); the measurement-chain
            # calibration terms (ν_y, δ_tr — no box bound) keep their own λ_cal
            l_nuis = _nuisance_prior(model, l2ref_sigma_deg, None, sdelta_sigma_ln,
                                     ex_sigma_ln, None, l1ref_sigma_deg)
            l_cal = _nuisance_prior(model, 0.0, nu_y_sigma_ln, None, None,
                                    dtr_sigma_frac, l1ref_sigma_deg, latent=False)
            pen = lam * (l_prior + l_nuis) + lam_cal * l_cal
        pen = pen + (lam if lam_cal is None else lam_cal) * model.blur_chi2()
        pen.backward()
        tot += float(pen)
        opt.step()
        sched.step()
        hist.append(tot)
        if verbose and i % 25 == 0:
            print(f"  it {i:4d}: total {tot:.5e}", flush=True)
    with torch.no_grad():
        pulls = (model.delta_norm / model.s.sigma_norm).cpu().numpy()
        span = np.array([model.s.norm["knob_high"][j] - model.s.norm["knob_low"][j]
                         for j in model.s.knob_index])
        delta_phys = model.delta_norm.cpu().numpy() * span
    return {"loss_history": hist,
            "delta_phys": dict(zip(model.s.fit_knobs, map(float, delta_phys))),
            "pulls": dict(zip(model.s.fit_knobs, map(float, pulls))),
            "dtr": model.dtr.detach().cpu().tolist(),
            "nu_y": float(torch.exp(model.log_nu_y)),
            "sdelta": float(torch.exp(model.log_sdelta)),
            "ex": float(torch.exp(model.log_ex)),
            "veff": float(model.v_nominal * (1.0 + model.veff_fraction())),
            **_stage_d2_state(model)}


def eval_loss_chunked(model, targets, target_splits, mask=None,
                      step_weights=None, targets_off=None, w_off=0.0,
                      off_step_weights=None, chunk=8) -> dict:
    """No-grad evaluation of the chunked-loss components + per-image TVs. 'off' is the
    plain mean TCAV-off TV (what every Stage D / D2 log reports); 'off_weighted' applies
    off_step_weights as the fit objective does (None without weights)."""
    B = model.base.shape[0]
    W = model.base_off.shape[0] if (targets_off is not None and w_off > 0) else 0
    tvs, l_split, l_off, l_off_w = [], 0.0, 0.0, 0.0
    combined = W == B
    with torch.no_grad():
        for lo in range(0, B, chunk):
            rows = list(range(lo, min(lo + chunk, B)))
            if combined:
                imgs, splits, off = model.forward_full(rows=rows)
                d_off = (off - targets_off[rows]).abs().sum(dim=(-2, -1))
                l_off += float(d_off.sum())
                if off_step_weights is not None:
                    l_off_w += float((d_off * off_step_weights[rows]).sum())
            else:
                imgs, splits = model(rows=rows)
            diff = (imgs - targets[:, rows]).abs()
            if mask is not None:
                diff = diff * mask
            tvs.append(diff.sum(dim=(-2, -1)).cpu())
            l_split += float((splits - target_splits[:, rows]).abs().sum())
        if not combined:
            for lo in range(0, W, chunk):
                rows = list(range(lo, min(lo + chunk, W)))
                off = model.forward_off(rows=rows)
                d_off = (off - targets_off[rows]).abs().sum(dim=(-2, -1))
                l_off += float(d_off.sum())
                if off_step_weights is not None:
                    l_off_w += float((d_off * off_step_weights[rows]).sum())
    per_img = torch.cat(tvs, dim=1)  # (2, B)
    weighted = per_img * step_weights.cpu() if step_weights is not None else per_img
    return {"per_image_tv": per_img.numpy(), "img": float(weighted.mean()),
            "split": l_split / (2 * B), "off": l_off / max(W, 1),
            "off_weighted": l_off_w / max(W, 1) if off_step_weights is not None else None}


def calibrate_veff(setup: FitSetup, cal_scaled: float,
                   v_probe: float = 28e6) -> float:
    """V_eff anchored via the AS-BUILT fit segment (Stage-D critic C1): the V at
    which the segment's numerically-linearized streak calibration |dx_out/dtau_in|
    (R[0][4] of the full DKD map with the TDC POWERED — not the thin-kick analytic,
    which Stage A measured 1–6% off) equals the measured cal_scaled (m-screen per
    m-z, e.g. 14.40 for E300_15673). The segment is used AS CONSTRUCTED (incl. any
    appended DTOTR2 drift) so the geometry factor appears exactly once; the TDC
    kick is linear in V, so one probe linearization suffices. TDC state restored."""
    tdc = element_by_name(setup.segment, "XTCAVF")
    v0, phi0 = tdc.voltage, tdc.phase
    dev = torch.device(setup.device)
    try:
        tdc.voltage = torch.tensor(float(v_probe), dtype=torch.float64, device=dev)
        tdc.phase = torch.tensor(0.0, dtype=torch.float64, device=dev)
        R = numerical_rmatrix(setup.segment, setup.spec["meta"]["ref_energy_eV"],
                              device=dev)
        streak = abs(float(R[0][4]))  # |dx/dtau| = |dx/dz| (tau = −z)
    finally:
        tdc.voltage, tdc.phase = v0, phi0
    return cal_scaled * v_probe / streak
