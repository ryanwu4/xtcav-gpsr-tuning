"""Surrogate side of the December slice-BPM test (Ryan 12-03): the beam at the two BPMs around the IP, BPMS 3156
(M5FF, after Q0FF) and 3218 (M0EX, after Q0D), as the slice BPM reads them, and its response to the 8 mover axes.
Per BPM, TCAV off:
  <bpm>_{x,y}_{drive,witness}   bunch centroids (um)
  <bpm>_align_{x,y}             drive - witness (um): the overlap objective
  <bpm>_eta_{x,y}_{bunch|all}   slope of position over relative energy deviation (mm per unit delta), weighted LSQ
  <bpm>_slice_{x,y}[k]          centroid of energy slice k (um): NSLICE equal-charge bins of delta over both bunches,
                                edges fixed at the base state (the surrogate bins the full beam; the machine cuts slices
                                with the BC20 collimators, see stageG_slicebpm_collimator.py)
Response: autodiff slopes (per um of mover) and central differences at +-50 and +-200 um, same random draws.
States: rows of fitted states (probe, run, step), the rows the Bmad collimator check tracks.

  cd xtcav-gpsr-tuning && XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    PYTHONPATH=$PWD/src:$PWD/scripts python scripts/stageG_slicebpm_model.py [--n 16384] [--tag v1]
-> results/stageG/slicebpm/model_<tag>.json
"""
import argparse
import json
from pathlib import Path

import cheetah
import numpy as np
import torch

import stageF_score_bmad_probe as S
import stageG_mover_jacobian as J
from stageG_mover_jacobian import MOVERS, poly2, wmean

REPO = Path(__file__).resolve().parents[1]
BPMS = {"bpm3156": "M5FF", "bpm3218": "M0EX"}
NSLICE = 8
STEPS_UM = (50.0, 200.0)
STATES = {   # name: (probe, run, step[, point]) -- the Bmad collimator check's rows (spacing ~150 um, as on 12-03);
             # point: the probe's point (default "fit"; a probe of several fitted states names them)
    "E331_16021_37": ("s2e_efb_probe_E331_nolatent_norowcorr_r2_cont", "16021", 37),
    "E300_15668_6": ("s2e_efb_probe_E300_nolatent_norowcorr_prior_cont_dir05", "15668", 6),
    # 12-03 beam (session D1203), random-start fit; block B11 (19:30-20:00, laser heater off as on 12-04), step 8:
    # deploy separation 156 um, drive sigma_z 41 um, L1 -23.1, L2 PDES -42.6
    "D1203_r1_B11_8": ("s2e_efb_probe_D1203_fits", "B11", 8, "r1"),
    # the block's base state (12-04 04:50): B10 step 2 (19:00-19:30, heater off), separation 158 um, drive sigma_z
    # 38 um; among the best rows of the evening in Bmad (TV 0.53) and the surrogate (0.45); B11 step 8 is 0.86 in Bmad
    "D1203_r1_B10_2": ("s2e_efb_probe_D1203_fits", "B10", 2, "r1"),
    # the restricted (identified-directions) fit at the same row: its movers sit within +-0.32 mm, the full fits' at 0.5-1.2
    "D1203_sub_B10_2": ("s2e_efb_probe_D1203_sub", "B10", 2, "sub"),
    # option A (12-04 07:30): L2 per step from the BC14 energy budget, prior start; Bmad 0.698, better than the PDES
    # fits by 0.015-0.024 (paired); B10 step 2 Bmad 0.53
    "D1203_E_B10_2": ("s2e_efb_probe_D1203_E", "B10", 2, "E"),
    # option A's two random starts at the same row (12-04 08:30; robustness of the columns)
    "D1203_Er1_B10_2": ("s2e_efb_probe_D1203_E_starts", "B10", 2, "Er1"),
    "D1203_Er2_B10_2": ("s2e_efb_probe_D1203_E_starts", "B10", 2, "Er2"),
}


def wquantile_edges(d, w, n):
    o = torch.argsort(d)
    cw = torch.cumsum(w[o], 0) / w.sum()
    inner = [d[o][torch.searchsorted(cw, torch.tensor(k / n, dtype=cw.dtype, device=cw.device))] for k in range(1, n)]
    lo, hi = d.min() - 1.0, d.max() + 1.0                       # open outer bins
    return torch.stack([lo, *inner, hi])


class BPMProbe(J.Probe):
    def __init__(self, m, k0, n):
        super().__init__(m, k0, n)
        flat = list(m.s.segment.flattened().elements)
        names = [e.name.upper() for e in flat]
        self.segs = {b: cheetah.Segment(flat[: names.index(ele) + 1]) for b, ele in BPMS.items()}
        self.slice_edges = None

    def measure(self, beam, qd, qw):
        m, n = self.m, qd.shape[1]
        for i, (quad, k1b) in enumerate(zip(m._quads, m._k1_base)):   # the fitted FF trims, as m._beam sets them
            quad.k1 = k1b * (1.0 + m.dtr[i])
        m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=self.k0.device)
        q = torch.cat([qd[0], qw[0]])
        bunches = (("drive", slice(0, n), qd[0]), ("witness", slice(n, q.shape[0]), qw[0]))
        out = {}
        for b, seg in self.segs.items():
            p = seg.track(beam).particles[0]
            d = p[:, 5]
            if self.slice_edges is None:
                self.slice_edges = wquantile_edges(d.detach(), q.detach(), NSLICE)
            for name, i in (("x", 0), ("y", 2)):
                cen = {}
                for bn, sl, w in bunches:
                    if w.numel() == 0:
                        continue
                    u_, dd = p[sl, i], d[sl]
                    cen[bn] = wmean(u_, w)
                    out[f"{b}_{name}_{bn}"] = cen[bn] * 1e6
                    out[f"{b}_eta_{name}_{bn}"] = poly2(u_ - cen[bn], dd - wmean(dd, w), w)[0] * 1e3
                if len(cen) == 2:
                    out[f"{b}_align_{name}"] = (cen["drive"] - cen["witness"]) * 1e6
                c = wmean(p[:, i], q)
                out[f"{b}_eta_{name}_all"] = poly2(p[:, i] - c, d - wmean(d, q), q)[0] * 1e3
                v = J.binned_means(p[:, i], d, q, self.slice_edges) * 1e6
                for s in range(NSLICE):
                    out[f"{b}_slice_{name}[{s}]"] = v[s]
        return out


@torch.no_grad()
def central(p, keys):
    res = {}
    for j, mv in enumerate(MOVERS):
        for h in STEPS_UM:
            f = {}
            for sgn in (+1, -1):
                u = torch.zeros(len(MOVERS), dtype=torch.float64, device=p.k0.device)
                u[j] = sgn * h * 1e-6
                o = p(u)
                f[sgn] = np.array([float(o[k]) for k in keys])
            res[f"{mv}|{h:g}"] = ((f[+1] - f[-1]) / (2 * h)).tolist()          # per um
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--states", nargs="+", default=None, help="only these STATES (default: all)")
    a = ap.parse_args()
    out = REPO / "results/stageG/slicebpm"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, (probe, run, step, *point) in STATES.items():
        if a.states and name not in a.states:
            continue
        pt = json.loads((REPO / "data" / probe / "probe.json").read_text())["points"][point[0] if point else "fit"]
        m, _, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
        i = pos[(run, step)]
        k0 = m.knobs().detach()[[i]].clone()
        p = BPMProbe(m, k0, a.n)
        keys, f0, Jac = J.jacobian(p)
        res = {"state": name, "probe": probe, "fit": pt["fit"], "run": run, "step": step, "row": i,
               "movers_m": p.base_m.tolist(), "slice_edges_delta": p.slice_edges.tolist(), "keys": keys,
               "f0": f0.tolist(), "J_autodiff_per_um": Jac.tolist(), "J_central_per_um": central(p, keys)}
        results.append(res)
        print(f"{name}: row {i}, {len(keys)} quantities", flush=True)
        del m, p
        torch.cuda.empty_cache()
    path = out / f"model_{a.tag}.json"
    path.write_text(json.dumps({"movers": MOVERS, "bpms": BPMS, "nslice": NSLICE, "steps_um": STEPS_UM,
                                "n_per_bunch": a.n, "states": results}))
    print(path)


if __name__ == "__main__":
    main()
