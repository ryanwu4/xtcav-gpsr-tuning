"""How much the sextupole movers change compression in the surrogate at tonight's base state (12-04, after Sergei
Kladov's 11-19 scans note '1.7 mm R56 per 0.8 mm' for S2EL_X + S2ER_X and call S1EL_X - 0.98 S1ER_X R56-free).

At the response file's state (D1203_E_B10_2: fit on the energy budget, block 10 step 2) the surrogate's beam (same
latent draws for every setting) is evaluated with mover offsets changed; per bunch: the z - delta slope (its change =
the effective R56 change), sigma_z, and the drive - witness spacing. Model mover offsets, not GUI setpoints.

  (fit env) python scripts/stageG_d1203_mover_r56.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageF_score_bmad_probe as S  # noqa: E402
import stageG_mover_jacobian as J  # noqa: E402
from stageG_mover_jacobian import MOVERS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def stats(beam, qd, qw):
    p = beam.particles[0]
    n = qd.shape[1]
    out = {}
    for b, sl, w in (("drive", slice(0, n), qd[0]), ("witness", slice(n, None), qw[0])):
        z, d = p[sl, 4].double(), p[sl, 5].double()
        w = w.double() / w.sum()
        zm, dm = (w * z).sum(), (w * d).sum()
        out[f"slope_{b}"] = float((w * (z - zm) * (d - dm)).sum() / (w * (d - dm) ** 2).sum()) * 1e3     # mm per unit delta
        out[f"sz_{b}"] = float(torch.sqrt((w * (z - zm) ** 2).sum())) * 1e6
        out[f"z_{b}"] = float(zm) * 1e6
    out["spacing"] = out["z_drive"] - out["z_witness"]
    return out


@torch.no_grad()
def main():
    pt = json.loads((REPO / "data/s2e_efb_probe_D1203_E/probe.json").read_text())["points"]["E"]
    m, _, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    k0 = m.knobs().detach()[[pos[("B10", 2)]]].clone()
    pr = J.Probe(m, k0, 32768)
    ix = {k: MOVERS.index(k) for k in MOVERS}

    def at(**mm):
        u = torch.zeros(len(MOVERS), dtype=torch.float64, device=k0.device)
        for k, v in mm.items():
            u[ix[k]] = v * 1e-3
        return stats(*m._beam(pr.knobs(u), None))
    base = at()
    print(f"base: drive sigma_z {base['sz_drive']:.1f} um, witness {base['sz_witness']:.1f} um, spacing {base['spacing']:.1f} um, "
          f"z-delta slope drive {base['slope_drive']:+.2f} / witness {base['slope_witness']:+.2f} mm")
    cases = [("S2EL_x +0.2", dict(S2EL_xOffset=0.2)), ("S2ER_x +0.2", dict(S2ER_xOffset=0.2)),
             ("S2EL_x + S2ER_x, +0.2 each", dict(S2EL_xOffset=0.2, S2ER_xOffset=0.2)),
             ("S2EL_x - S2ER_x, +-0.2", dict(S2EL_xOffset=0.2, S2ER_xOffset=-0.2)),
             ("S1EL_x +0.2", dict(S1EL_xOffset=0.2)), ("S1ER_x +0.2", dict(S1ER_xOffset=0.2)),
             ("S1EL_x - 0.98 S1ER_x, +0.2", dict(S1EL_xOffset=0.2, S1ER_xOffset=-0.196)),
             ("S2EL_y +0.2", dict(S2EL_yOffset=0.2)), ("S2ER_y +0.2", dict(S2ER_yOffset=0.2)),
             ("tonight's test detune S2EL_x +0.30, S2ER_x -0.25", dict(S2EL_xOffset=0.30, S2ER_xOffset=-0.25))]
    sens = {}
    for k in MOVERS:                                       # central differences +-0.2 mm, per mm of model offset
        hi, lo = at(**{k: 0.2}), at(**{k: -0.2})
        sens[k] = {q: (hi[q] - lo[q]) / 0.4 for q in ("spacing", "sz_drive", "sz_witness", "slope_drive")}
        print(f"{k:14s} per mm: spacing {sens[k]['spacing']:+7.2f} um, drive sigma_z {sens[k]['sz_drive']:+6.2f} um, "
              f"witness sigma_z {sens[k]['sz_witness']:+6.2f} um, drive z-delta slope {sens[k]['slope_drive']:+.3f} mm "
              f"(+0.2 / -0.2: spacing {hi['spacing'] - base['spacing']:+.2f} / {lo['spacing'] - base['spacing']:+.2f})")
    out = REPO / "results/stageG/slicebpm/spacing_sens_D1203_E_B10_2.json"
    out.write_text(json.dumps({"state": "D1203_E_B10_2", "units": "um per mm of MODEL mover offset", "base": base,
                               "per_mm": sens}, indent=1))
    print(out)
    for name, mm in cases:
        r = at(**mm)
        print(f"{name:52s} d(slope) drive {r['slope_drive'] - base['slope_drive']:+.3f} witness "
              f"{r['slope_witness'] - base['slope_witness']:+.3f} mm | d sigma_z drive {r['sz_drive'] - base['sz_drive']:+.2f} "
              f"witness {r['sz_witness'] - base['sz_witness']:+.2f} um | d spacing {r['spacing'] - base['spacing']:+.2f} um")


if __name__ == "__main__":
    main()
