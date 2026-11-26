"""How large should a sextupole-mover step be to measure its Jacobian? (Ryan 11-26, for the December run plan's
Jacobian calibration.) Surrogate only; the Bmad check is scripts/stageG_mover_fd_make.py + _score.py.

At each base state, the response of the beam to each of the 8 mover axes (S1EL, S2EL, S2ER, S1ER; x and y):
  local Jacobian    autodiff through the flow (fixed random draws) and the Cheetah stretch / segment
  finite steps      +-h for h in SIZES_UM, the same draws: central (f+ - f-) / 2h and one-sided (f+ - f0) / h
                    against the autodiff slope, and the step's response f(+h) - f0 itself
Beam quantities (TCAV off), per bunch and between the bunches:
  IP (MIP)          centroids x, x', y, y' (drive, witness), drive - witness offsets of each ("alignment"),
                    slice dispersion: slope of x, x', y, y' over the relative energy deviation within each bunch
                    (eta, weighted least squares) and its second-order term (the centroid shift at 1 sigma_delta),
                    whole-beam energy slices (NSLICE bins over both bunches) with their x, x', y, y' centroids
                    (Ryan: Yiheng's slice BPM = x, y, x', y' of energy slices at the IP from the BPMs either side),
                    normalized rms emittances and rms sizes per bunch
  DTOTR2            x centroid of each screen row (energy axis), per-bunch x centroid and x-over-y slope
States: golden (the energy-feedback sweep set's baseline, golden injector, golden FF), and the E300 / E331 fits
(PROBES below, the states Bmad was tracked at), several fitted rows each.

  cd xtcav-gpsr-tuning && XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    PYTHONPATH=$PWD/src python scripts/stageG_mover_jacobian.py [--n 16384] [--tag TAG]
-> results/stageG/mover_jacobian/jacobian_<tag>.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cheetah
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402

MOVERS = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset",
          "S1ER_xOffset", "S1ER_yOffset"]
SIZES_UM = [10, 25, 50, 100, 200, 400, 700, 1000]
NSLICE, NROW = 16, 24
IP = "MIP"
PROBES = {"E300": "data/s2e_efb_probe_E300_nolatent_norowcorr_r3", "E331": "data/s2e_efb_probe_E331_nolatent_norowcorr_r3"}
TARGET_SPACING_UM = (120.0, 200.0, 300.0)
SWEEP = Path(__file__).resolve().parents[2] / "twobunch-s2e-rl/.worktrees/rl_newframe/src/twobunch_s2e_rl/datagen/sweep_params.py"
MC2 = 0.51099895e6


def wmean(v, w):
    return (v * w).sum(-1) / w.sum(-1)


def wcov(a, b, w):
    return wmean((a - wmean(a, w)) * (b - wmean(b, w)), w)


def poly2(u, d, w):
    """Weighted least squares u = c0 + c1 d + c2 d^2 (d centred): (c1, c2)."""
    A = torch.stack([torch.ones_like(d), d, d * d], -1)
    Aw = A * w[:, None]
    c = torch.linalg.solve(A.T @ Aw, Aw.T @ u)
    return c[1], c[2]


def binned_means(v, key, w, edges):
    """Weighted mean of v in each bin of key (fixed edges); empty bins -> nan."""
    idx = torch.bucketize(key.detach(), edges[1:-1])
    inside = (key.detach() >= edges[0]) & (key.detach() <= edges[-1])
    out = []
    for i in range(len(edges) - 1):
        s = inside & (idx == i)
        out.append(wmean(v[s], w[s]) if int(s.sum()) > 20 else torch.full((), float("nan"), dtype=v.dtype, device=v.device))
    return torch.stack(out)


class Probe:
    """The beam quantities of one state's model at one row, as a function of the 8 mover offsets (m)."""

    def __init__(self, m, k0, n):
        self.m = m
        flat = list(m.s.segment.flattened().elements)          # the fit's segment may be nested (DTOTR2 extra drift)
        names = [e.name.upper() for e in flat]
        self.seg_ip = cheetah.Segment(flat[: names.index(IP) + 1])
        keys = list(m.s.norm["knob_keys"])
        lo, hi = (np.array(m.s.norm[q], float) for q in ("knob_low", "knob_high"))
        self.cols = [keys.index(k) for k in MOVERS]
        self.span = torch.tensor(hi[self.cols] - lo[self.cols], dtype=torch.float32, device=k0.device)
        self.base_m = torch.tensor(lo[self.cols], dtype=torch.float64) + k0[0, self.cols].double().cpu() * torch.tensor(hi[self.cols] - lo[self.cols])
        self.lo_m, self.hi_m = lo[self.cols], hi[self.cols]
        self.k0 = k0
        g = torch.Generator().manual_seed(20261126)
        ld = m.s.flow.latent_dim
        m.n = n
        m.zd = torch.randn(n, ld, generator=g).to(k0.device)
        m.zw = torch.randn(n, ld, generator=g).to(k0.device)
        self.edges = None

    def knobs(self, u):
        k = self.k0.clone()
        k[:, self.cols] = self.k0[:, self.cols] + (u.to(torch.float32) / self.span)[None]
        return k

    def __call__(self, u):
        beam, qd, qw = self.m._beam(self.knobs(u), None)
        return self.measure(beam, qd, qw)

    def measure(self, beam, qd, qw):
        """The beam quantities of a beam at the XTCAVF entrance (the surrogate's, or Bmad's: S.bmad_beam), TCAV off;
        drive = the first qd.shape[1] particles."""
        m, n = self.m, qd.shape[1]
        nw = qw.shape[1]
        for i, (quad, k1b) in enumerate(zip(m._quads, m._k1_base)):   # the fitted FF trims, as m._beam sets them
            quad.k1 = k1b * (1.0 + m.dtr[i])
        m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=self.k0.device)
        ip = self.seg_ip.track(beam).particles[0]
        scr = m.s.segment.track(beam).particles[0]
        q = torch.cat([qd[0], qw[0]])
        E0 = float(m.E_ref)
        if self.edges is None:                                   # fixed slice and row edges at the base state
            d_all = ip[:, 5].detach()
            qs = torch.tensor([0.01, 0.99], dtype=d_all.dtype, device=d_all.device)
            a, b = torch.quantile(d_all, qs)
            self.edges = torch.linspace(float(a), float(b), NSLICE + 1, dtype=d_all.dtype, device=d_all.device)
            ys = scr[:, 2].detach()
            a, b = torch.quantile(ys, qs)
            self.row_edges = torch.linspace(float(a), float(b), NROW + 1, dtype=ys.dtype, device=ys.device)
        out = {}
        cen = {}
        for b, sl, w in (("drive", slice(0, n), qd[0]), ("witness", slice(n, n + nw), qw[0])):
            x, px, y, py, d = (ip[sl, i] for i in (0, 1, 2, 3, 5))
            dc = d - wmean(d, w)
            sd = torch.sqrt(wmean(dc * dc, w))
            gam = E0 * (1.0 + wmean(d, w)) / MC2
            for name, u_, sc in (("x", x, 1e6), ("xp", px, 1e6), ("y", y, 1e6), ("yp", py, 1e6)):
                c = wmean(u_, w)
                cen[(b, name)] = c
                out[f"ip_{name}_{b}"] = c * sc                                             # um / urad
                c1, c2 = poly2(u_ - c, dc, w)
                out[f"ip_eta_{name}_{b}"] = c1 * 1e3                                       # mm (mrad) per unit delta
                out[f"ip_t2_{name}_{b}"] = c2 * sd * sd * sc                               # um (urad) at 1 sigma_delta
            for p, u_, up in (("x", x, px), ("y", y, py)):
                ex = torch.sqrt(wcov(u_, u_, w) * wcov(up, up, w) - wcov(u_, up, w) ** 2) * gam
                eta, etap = wcov(u_, dc, w) / (sd * sd), wcov(up, dc, w) / (sd * sd)
                ub, upb = u_ - eta * dc, up - etap * dc                                      # betatron part
                exb = torch.sqrt(wcov(ub, ub, w) * wcov(upb, upb, w) - wcov(ub, upb, w) ** 2) * gam
                out[f"ip_emit_{p}_{b}"] = ex * 1e6                                         # um
                out[f"ip_emit_beta_{p}_{b}"] = exb * 1e6
                out[f"ip_sig_{p}_{b}"] = torch.sqrt(wcov(u_, u_, w)) * 1e6
            sx, sy = scr[sl, 0], scr[sl, 2]
            out[f"scr_x_{b}"] = wmean(sx, w) * 1e6
            out[f"scr_slope_{b}"] = wcov(sx, sy, w) / wcov(sy, sy, w)
        for name, sc in (("x", 1e6), ("xp", 1e6), ("y", 1e6), ("yp", 1e6)):
            out[f"ip_align_{name}"] = (cen[("drive", name)] - cen[("witness", name)]) * sc
        out["scr_align_x"] = out["scr_x_drive"] - out["scr_x_witness"]
        dall = ip[:, 5]
        for name, i, sc in (("x", 0, 1e6), ("xp", 1, 1e6), ("y", 2, 1e6), ("yp", 3, 1e6)):
            v = binned_means(ip[:, i], dall, q, self.edges) * sc
            for s in range(NSLICE):
                out[f"ip_slice_{name}[{s:02d}]"] = v[s]
        v = binned_means(scr[:, 0], scr[:, 2], q, self.row_edges) * 1e6
        for s in range(NROW):
            out[f"scr_row_x[{s:02d}]"] = v[s]
        return out


def jacobian(p):
    u = torch.zeros(len(MOVERS), dtype=torch.float64, device=p.k0.device, requires_grad=True)
    out = p(u)
    keys = list(out)
    J = np.full((len(keys), len(MOVERS)), np.nan)
    for i, k in enumerate(keys):
        o = out[k]
        if not torch.isfinite(o) or not o.requires_grad:
            continue
        g, = torch.autograd.grad(o, u, retain_graph=True, allow_unused=True)
        if g is not None:
            J[i] = g.detach().cpu().numpy() * 1e-6               # per um of mover
    f0 = np.array([float(out[k]) for k in keys])
    return keys, f0, J


@torch.no_grad()
def steps(p, keys):
    res = {}
    for j, mv in enumerate(MOVERS):
        for h in SIZES_UM:
            for sgn in (+1, -1):
                tgt = float(p.base_m[j]) + sgn * h * 1e-6
                if not (p.lo_m[j] <= tgt <= p.hi_m[j]):
                    res[(mv, h, sgn)] = None
                    continue
                u = torch.zeros(len(MOVERS), dtype=torch.float64, device=p.k0.device)
                u[j] = sgn * h * 1e-6
                o = p(u)
                res[(mv, h, sgn)] = np.array([float(o[k]) for k in keys])
    return res


def golden_knobs(m, device):
    spec = importlib.util.spec_from_file_location("sweep_params", SWEEP)
    sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
    kk, lo_s, hi_s, base = sp.resolve_sweep_set("xtcav25_l0b25_inj13f")
    base = {**base, **sp.injector_golden(list(sp.INJECTOR_F_PARAMS))}
    norm = m.s.norm
    keys, lo, hi = norm["knob_keys"], np.array(norm["knob_low"], float), np.array(norm["knob_high"], float)
    v = []
    for j, k in enumerate(keys):
        if k.endswith("ER_dkG"):
            i = k[1]
            phys = base[f"S{i}ERkG"] - base[f"S{i}ELkG"]
        else:
            phys = base[k]
        v.append((phys - lo[j]) / (hi[j] - lo[j]))
    return torch.tensor([v], dtype=torch.float32, device=device), {k: base[k] for k in ("L1PhaseSet", "L2PhaseSet")}


def run_state(name, m, k0, n, meta):
    p = Probe(m, k0, n)
    keys, f0, J = jacobian(p)
    fd = steps(p, keys)
    return {"state": name, **meta, "movers_m": p.base_m.tolist(), "keys": keys, "f0": f0.tolist(), "J_per_um": J.tolist(),
            "steps": [{"mover": mv, "h_um": h, "sign": s, "f": None if v is None else v.tolist()} for (mv, h, s), v in fd.items()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--quick", action="store_true", help="one row per fitted state, no golden")
    a = ap.parse_args()
    dev = "cuda"
    out = REPO / "results/stageG/mover_jacobian"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for ses, pdir in PROBES.items():
        probe = json.loads((REPO / pdir / "probe.json").read_text())
        pt = probe["points"]["fit"]
        m, t, pos, rows = S.build(REPO / pt["fit"], pt["state"], dev)
        with torch.no_grad():
            K = m.knobs().detach()
            sp = np.array([S.cnf_spacing(m, i) for i in range(K.shape[0])]) * 1e6
        targets = TARGET_SPACING_UM[1:2] if a.quick else TARGET_SPACING_UM
        run_step = {i: rs for rs, i in pos.items()}
        for tgt in targets:
            i = int(np.nanargmin(np.abs(sp - tgt)))
            meta = {"fit": pt["fit"], "row": i, "run": run_step[i][0], "step": run_step[i][1], "spacing_um": float(sp[i]),
                    "target_spacing_um": tgt}
            print(f"{ses} row {i} (run {run_step[i][0]} step {run_step[i][1]}): spacing {sp[i]:.0f} um", flush=True)
            results.append(run_state(f"{ses}_sp{int(tgt)}", m, K[[i]].clone(), a.n, meta))
        if ses == "E300" and not a.quick:
            with torch.no_grad():
                m.ff_pull.zero_()
                m.dtr.zero_()
            kg, l12 = golden_knobs(m, dev)
            print(f"golden: L1 {l12['L1PhaseSet']} L2 {l12['L2PhaseSet']}", flush=True)
            results.append(run_state("golden", m, kg, a.n, {"fit": "golden (sweep set baseline, golden injector, golden FF; E300's spectrometer)", **l12}))
        del m
        torch.cuda.empty_cache()
    path = out / f"jacobian_{a.tag}.json"
    path.write_text(json.dumps({"movers": MOVERS, "sizes_um": SIZES_UM, "n_per_bunch": a.n, "nslice": NSLICE, "nrow": NROW, "states": results}))
    print(path)


if __name__ == "__main__":
    main()
