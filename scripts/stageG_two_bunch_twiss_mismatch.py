"""Can one linear match put both bunches on the golden Twiss? The mutual mismatch (BMAG) between the drive's and the
witness's own Twiss is invariant under linear transport, so no quad setting and no linear rescaling of the whole beam
changes it. With mutual BMAG B the best common target leaves each bunch at sqrt((B + 1) / 2).
  python scripts/stageG_two_bunch_twiss_mismatch.py <beam.h5> [...]     (Impact-T beams at L0AFEND or any saved beam)
rms Twiss from the (u, u') covariance per bunch (bunches split by weight), all particles and the 90 % core."""
import sys

import numpy as np
from pmd_beamphysics import ParticleGroup


def twiss(u, up):
    c = np.cov(u, up); e = np.sqrt(np.linalg.det(c))
    return c[0, 0] / e, -c[0, 1] / e, e                      # beta, alpha, geometric emittance


def core(u, up, frac):
    b, a, e = twiss(u - u.mean(), up - up.mean())
    g = (1 + a * a) / b
    J = g * (u - u.mean()) ** 2 + 2 * a * (u - u.mean()) * (up - up.mean()) + b * (up - up.mean()) ** 2
    keep = J <= np.quantile(J, frac)
    return u[keep], up[keep]


def bmag(t1, t2):
    (b1, a1, _), (b2, a2, _) = t1, t2
    return 0.5 * (b1 * (1 + a2 * a2) / b2 - 2 * a1 * a2 + b2 * (1 + a1 * a1) / b1)


for f in sys.argv[1:]:
    P = ParticleGroup(f); w = np.asarray(P.weight); tags = np.unique(w)
    sel = {"drive": w == tags.max(), "witness": w == tags.min(), "both": np.ones(len(w), bool)}
    print(f"{f.split('/data/')[-1][-70:]}: E {P['mean_energy'] / 1e6:.2f} MeV, drive / witness {sel['drive'].sum()} / {sel['witness'].sum()}")
    for frac in (1.0, 0.9):
        out = []
        for plane, (u, pu) in (("x", (P.x, P.px)), ("y", (P.y, P.py))):
            t = {}
            for k, s in sel.items():
                uu, up = u[s], pu[s] / P.pz[s]
                if frac < 1: uu, up = core(uu, up, frac)
                t[k] = twiss(uu, up)
            B = bmag(t["drive"], t["witness"])
            out.append(f"{plane}: beta d / w {t['drive'][0]:.2f} / {t['witness'][0]:.2f} m, alpha {t['drive'][1]:+.2f} / {t['witness'][1]:+.2f}, "
                       f"mutual BMAG {B:.2f} -> best common target {np.sqrt((B + 1) / 2):.2f} each; "
                       f"whole beam matched: drive {bmag(t['drive'], t['both']):.2f}, witness {bmag(t['witness'], t['both']):.2f}")
        print(f"  {'all particles' if frac == 1 else '90 % core   '} | " + " | ".join(out))
