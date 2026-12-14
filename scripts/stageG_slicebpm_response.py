"""Model response file for the slice-BPM runtime tool on facet-srv01 (Ryan 12-04: Jacobian corrections during the
block, computed next to the slice-BPM files; scripts/slicebpm_runtime.py reads this file, numpy only).

At one fitted state (probe, run, step, point; stageG_slicebpm_model.STATES) the surrogate's beam at BPMs 3156 (M5FF)
and 3218 (M0EX), TCAV off, binned in relative energy delta (fixed fine bins at the base state, 0.1 % to 99.9 % of the
charge, BIN_MEV wide): per bin the drive and witness charge and the charge-weighted x, y at both BPMs (um), and their
change per um of each of the 8 mover offsets (central differences at +-H_UM, the same random draws). The runtime tool
lines the bins up with a measured scan's charge profile and averages them over the jaw window of each shot, so any
slice definition on the measured energy axis gets its model value and Jacobian by linear algebra.

Grid: the same at effective L1 / L2 phases shifted by DL1 x DL2 deg about the row (the re-anchor's offsets pick the
point). --sensitivity: how much the 8-slice Jacobian columns change with the L1 / L2 shifts and with other things that
are not re-anchored (mover offsets, BC20 energy, charge, delay, drive share, S2ER), per axis: cos and norm ratio
against the base columns.

  XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD/src:$PWD/scripts \\
    python scripts/stageG_slicebpm_response.py --state D1203_r1_B11_8 [--n 32768] [--sensitivity] [--tag v1]
-> results/stageG/slicebpm/response_<state>_<tag>.json (+ sensitivity_<state>_<tag>.json)
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import stageF_score_bmad_probe as S
import stageG_mover_jacobian as J
from stageG_mover_jacobian import MOVERS
from stageG_slicebpm_model import BPMS, STATES, BPMProbe, wquantile_edges

REPO = Path(__file__).resolve().parents[1]
BIN_MEV = 2.0
H_UM = 200.0
DL1 = (-1.0, 0.0, 1.0)
DL2 = (-2.0, -1.0, 0.0, 1.0, 2.0)
NSLICE = 8
CH = (("x1", "bpm3156", 0), ("y1", "bpm3156", 2), ("x2", "bpm3218", 0), ("y2", "bpm3218", 2))


class FineProbe(BPMProbe):
    """Per fine delta bin: drive / witness charge and the charge-weighted x, y at both BPMs (bins fixed at first call)."""

    def __init__(self, m, k0, n, e_ref_gev):
        super().__init__(m, k0, n)
        self.e_ref = e_ref_gev
        self.fine = None

    @torch.no_grad()
    def measure(self, beam, qd, qw):
        m, n = self.m, qd.shape[1]
        for i, (quad, k1b) in enumerate(zip(m._quads, m._k1_base)):
            quad.k1 = k1b * (1.0 + m.dtr[i])
        m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=self.k0.device)
        q = torch.cat([qd[0], qw[0]]).double()
        is_w = torch.zeros_like(q, dtype=torch.bool)
        is_w[n:] = True
        out = {}
        for ch, bpm, col in CH:
            p = self.segs[bpm].track(beam).particles[0]
            d = p[:, 5].double()
            if self.fine is None:
                o = torch.argsort(d)
                cw = torch.cumsum(q[o], 0) / q.sum()
                lo = float(d[o][torch.searchsorted(cw, torch.tensor(0.001, dtype=cw.dtype, device=cw.device))])
                hi = float(d[o][torch.searchsorted(cw, torch.tensor(0.999, dtype=cw.dtype, device=cw.device))])
                w = BIN_MEV * 1e-3 / self.e_ref
                nb = int(np.ceil((hi - lo) / w))
                self.fine = torch.tensor(lo + w * np.arange(nb + 1), dtype=torch.float64, device=d.device)
                self.slice_edges = wquantile_edges(d, q, NSLICE)
            idx = torch.bucketize(d, self.fine) - 1
            ok = (idx >= 0) & (idx < len(self.fine) - 1)
            nb = len(self.fine) - 1
            qb_d = torch.zeros(nb, dtype=torch.float64, device=d.device).index_add_(0, idx[ok & ~is_w], q[ok & ~is_w])
            qb_w = torch.zeros(nb, dtype=torch.float64, device=d.device).index_add_(0, idx[ok & is_w], q[ok & is_w])
            s = torch.zeros(nb, dtype=torch.float64, device=d.device).index_add_(0, idx[ok], q[ok] * p[ok, col].double())
            qt = qb_d + qb_w
            out[ch] = torch.where(qt > 0, s / qt.clamp_min(1e-30), torch.full_like(s, float("nan"))) * 1e6
            out[f"q_drive_{ch}"], out[f"q_witness_{ch}"] = qb_d, qb_w
            v = J.binned_means(p[:, col].double(), d, q, self.slice_edges) * 1e6
            out[f"slice_{ch}"] = v.double()
        return out


def response(p):
    """Base fine-bin values and their central differences per um of each mover (common random numbers)."""
    base = p(torch.zeros(len(MOVERS), dtype=torch.float64, device=p.k0.device))
    jac = {ch: np.zeros((len(p.fine) - 1, len(MOVERS))) for ch, _, _ in CH}
    jsl = {ch: np.zeros((NSLICE, len(MOVERS))) for ch, _, _ in CH}
    for j in range(len(MOVERS)):
        f = {}
        for sgn in (+1, -1):
            u = torch.zeros(len(MOVERS), dtype=torch.float64, device=p.k0.device)
            u[j] = sgn * H_UM * 1e-6
            f[sgn] = p(u)
        for ch, _, _ in CH:
            jac[ch][:, j] = ((f[+1][ch] - f[-1][ch]) / (2 * H_UM)).cpu().numpy()
            jsl[ch][:, j] = ((f[+1][f"slice_{ch}"] - f[-1][f"slice_{ch}"]) / (2 * H_UM)).cpu().numpy()
    return base, jac, jsl


def shifted(k0, cols_deg):
    """Row knobs with physical shifts {column: (index, span, delta)} applied (normalised knobs)."""
    k = k0.clone()
    for j, span, dv in cols_deg:
        k[:, j] = k[:, j] + float(dv) / float(span)
    return k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, help="a stageG_slicebpm_model.STATES name, or with --fit the name to give it")
    ap.add_argument("--fit", default=None, help="a fit JSON (its fitted state) instead of a STATES probe point (12-04 "
                    "evening refit: no Bmad probe of it)")
    ap.add_argument("--row", nargs=2, default=None, metavar=("RUN", "STEP"), help="with --fit: the fit's run and step")
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    t0 = time.time()
    if a.fit:
        probe, run, step, point = None, a.row[0], int(a.row[1]), ["fitted"]
        pt = {"fit": a.fit, "state": "fitted"}
    else:
        probe, run, step, *point = STATES[a.state]
        pt = json.loads((REPO / "data" / probe / "probe.json").read_text())["points"][point[0] if point else "fit"]
    m, _, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    i = pos[(run, step)]
    k0 = m.knobs().detach()[[i]].clone()
    keys = list(m.s.norm["knob_keys"])
    lo, hi = (np.array(m.s.norm[q], float) for q in ("knob_low", "knob_high"))
    span = hi - lo
    e_ref = float(m.E_ref) / 1e9 if float(m.E_ref) > 1e6 else float(m.E_ref)
    phys = {k: float(lo[j] + float(k0[0, j]) * span[j]) for j, k in enumerate(keys)}
    out = {"schema": "slicebpm_response/1", "created": datetime.now().isoformat(timespec="seconds"),
           "state": {"name": a.state, "probe": probe, "run": run, "step": step, "point": point[0] if point else "fit",
                     "fit": pt["fit"], "fit_state": pt["state"], "row": i, "inputs": phys},
           "E_ref_GeV": e_ref, "bin_MeV": BIN_MEV, "h_um": H_UM, "n_per_bunch": a.n, "movers": MOVERS,
           "channels": {ch: f"{bpm} {'x' if col == 0 else 'y'} (um)" for ch, bpm, col in CH},
           "note": "J = change per um of the MODEL mover offset (beam-magnet offset), not of the GUI setpoint", "grid": []}
    jl1, jl2 = keys.index("L1PhaseSet"), keys.index("L2PhaseSet")
    base_slices = None
    for d1 in DL1:
        for d2 in DL2:
            p = FineProbe(m, shifted(k0, [(jl1, span[jl1], d1), (jl2, span[jl2], d2)]), a.n, e_ref)
            base, jac, jsl = response(p)
            g = {"dL1_deg": d1, "dL2_deg": d2, "L1_deg": phys["L1PhaseSet"] + d1, "L2_deg": phys["L2PhaseSet"] + d2,
                 "delta_edges": p.fine.cpu().numpy().tolist(),
                 "q_drive": base["q_drive_x1"].cpu().numpy().tolist(), "q_witness": base["q_witness_x1"].cpu().numpy().tolist()}
            for ch, _, _ in CH:
                g[ch] = np.nan_to_num(base[ch].cpu().numpy(), nan=0.0).tolist()
                g[f"J_{ch}"] = np.nan_to_num(jac[ch], nan=0.0).tolist()
            out["grid"].append(g)
            if d1 == 0.0 and d2 == 0.0:
                base_slices = jsl
            print(f"grid dL1 {d1:+.0f} dL2 {d2:+.0f}: {len(g['q_drive'])} bins ({time.time() - t0:.0f} s)", flush=True)
            del p
    path = REPO / "results/stageG/slicebpm" / f"response_{a.state}_{a.tag}.json"
    path.write_text(json.dumps(out))
    print(path, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)
    if not a.sensitivity:
        return
    # how much the 8-slice columns move with things the runtime does not re-anchor
    pert = [("L1 -1 deg", {"L1PhaseSet": -1.0}), ("L1 +1 deg", {"L1PhaseSet": 1.0}),
            ("L2 -2 deg", {"L2PhaseSet": -2.0}), ("L2 -1 deg", {"L2PhaseSet": -1.0}),
            ("L2 +1 deg", {"L2PhaseSet": 1.0}), ("L2 +2 deg", {"L2PhaseSet": 2.0}),
            ("BC20 energy -10 MeV", {"BC20EnergyOffset": -1e7}), ("BC20 energy +10 MeV", {"BC20EnergyOffset": 1e7}),
            ("charge -97 pC", {"distgen:total_charge:value": -97.0}), ("charge +97 pC", {"distgen:total_charge:value": 97.0}),
            ("delay -0.75 ps", {"distgen:t_dist:dists:d2:avg_t:value": -0.75}),
            ("delay +0.75 ps", {"distgen:t_dist:dists:d2:avg_t:value": 0.75}),
            ("drive share -0.05", {"drive_fraction": -0.05}), ("drive share +0.05", {"drive_fraction": 0.05}),
            ("S2ER -35 kG", {"S2ER_dkG": -35.0}), ("S2ER +35 kG", {"S2ER_dkG": 35.0})]
    rng = np.random.default_rng(1204)
    for r in range(3):
        dirn = rng.normal(size=len(MOVERS))
        dirn *= 500.0 / np.abs(dirn).max()
        pert.append((f"movers random {r} (max 500 um)", {mv: float(v) * 1e-6 for mv, v in zip(MOVERS, dirn)}))
    sens = {"state": a.state, "axes": MOVERS, "rows": []}
    bcols = np.concatenate([base_slices[ch] for ch, _, _ in CH], 0)        # (4 x NSLICE, 8)
    for name, dv in pert:
        sh = []
        for k, v in dv.items():
            j = keys.index(k)
            new = phys[k] + v
            if not lo[j] <= new <= hi[j]:
                sh = None
                break
            sh.append((j, span[j], v))
        if sh is None:
            print(f"{name}: outside the box, skipped", flush=True)
            continue
        p = FineProbe(m, shifted(k0, sh), a.n, e_ref)
        p.fine, p.slice_edges = None, None
        _, _, jsl = response(p)
        cols = np.concatenate([jsl[ch] for ch, _, _ in CH], 0)
        row = {"perturbation": name, "cos": [], "ratio": [], "rel_change": []}
        for j in range(len(MOVERS)):
            b, c = bcols[:, j], cols[:, j]
            row["cos"].append(float(b @ c / (np.linalg.norm(b) * np.linalg.norm(c) + 1e-30)))
            row["ratio"].append(float(np.linalg.norm(c) / (np.linalg.norm(b) + 1e-30)))
            row["rel_change"].append(float(np.linalg.norm(c - b) / (np.linalg.norm(b) + 1e-30)))
        sens["rows"].append(row)
        print(f"{name:32s} rel change per axis " + " ".join(f"{v:5.2f}" for v in row["rel_change"]), flush=True)
        del p
    sp = REPO / "results/stageG/slicebpm" / f"sensitivity_{a.state}_{a.tag}.json"
    sp.write_text(json.dumps(sens, indent=1))
    print(sp, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
