"""Is the surrogate-against-Bmad image distance carried by the horizontal phase space? Per probe row both beams are
rendered through the fit's screen path three ways:

  as is        the scorer's comparison
  common x     in both beams each bunch's (x, x') at the TCAV entrance is replaced by the same Gaussian draw with the
               mean and covariance of BMAD's bunch, independent of z and energy: equal transverse blur and bunch offsets
               for both, so what is left is the longitudinal phase space (and y)
  own x        the same with each beam's OWN bunch mean and covariance: bunch offsets and sizes kept, the shape inside
               the bunch (tilt, tails, correlation with z and energy) removed
Nothing is fitted.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_xswap.py PROBE [EVERY]
-> results/stageG/gap/xswap_<probe>.json
"""
import json
import sys
from pathlib import Path

import cheetah
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "gap"
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402


def stats(beam, q, sl):
    p, w = beam.particles[0, sl, :2], q[sl] / q[sl].sum()
    mu = (p * w[:, None]).sum(0)
    c = ((p - mu).T * w) @ (p - mu)
    return mu, torch.linalg.cholesky(c)


def with_x(beam, qd, qw, src, gen):
    """beam with each bunch's (x, x') drawn from a Gaussian with the mean / covariance of src = [(mu, L) drive, witness]."""
    nd = qd.shape[1]
    p = beam.particles.clone()
    for sl, (mu, L) in zip((slice(0, nd), slice(nd, None)), src):
        n = p[0, sl].shape[0]
        eps = torch.randn(n, 2, generator=gen, dtype=torch.float64).to(p)
        p[0, sl, :2] = mu + eps @ L.T
    return cheetah.ParticleBeam(particles=p, energy=beam.energy, particle_charges=beam.particle_charges,
                                survival_probabilities=beam.survival_probabilities, s=beam.s, species=beam.species)


@torch.no_grad()
def main():
    name = sys.argv[1]
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    rows = [r for r in probe["rows"] if r["point"] == "fit"][::every]
    out = []
    for r in rows:
        i = pos[(r["run"], r["step"])]
        slots = [s for s in (0, 1) if float(t["images"][s, i].sum()) > 0]
        bs, qd, qw = m._beam(m.knobs()[[i]], [i])
        bb, qdb, qwb, _ = S.bmad_beam(m, pdir / f"sample_{r['idx']:05d}_XTCAVF.h5")
        qs, qb = torch.cat([qd, qw], 1)[0], torch.cat([qdb, qwb], 1)[0]
        ns, nb = qd.shape[1], qdb.shape[1]
        st_s = [stats(bs, qs, slice(0, ns)), stats(bs, qs, slice(ns, None))]
        st_b = [stats(bb, qb, slice(0, nb)), stats(bb, qb, slice(nb, None))]
        rec = {"run": r["run"], "step": int(r["step"]), "scan_deg": float(r["scan_deg"])}
        variants = {"as_is": (bs, bb),
                    "common_x": (with_x(bs, qd, qw, st_b, torch.Generator().manual_seed(1)), with_x(bb, qdb, qwb, st_b, torch.Generator().manual_seed(2))),
                    "own_x": (with_x(bs, qd, qw, st_s, torch.Generator().manual_seed(1)), with_x(bb, qdb, qwb, st_b, torch.Generator().manual_seed(2)))}
        for lab, (a, b) in variants.items():
            ia, ib = S.render(m, a, qd, qw, i)[0], S.render(m, b, qdb, qwb, i)[0]
            rec[lab] = float(np.mean([float((ia[s, 0] - ib[s, 0]).abs().sum()) for s in slots]))
            rec[lab + "_meas"] = float(np.mean([float((ib[s, 0] - t["images"][s, i]).abs().sum()) for s in slots]))
        # noise floor of the Gaussian replacement: Bmad's beam with two different draws of the same Gaussian
        b2 = with_x(bb, qdb, qwb, st_b, torch.Generator().manual_seed(3))
        ia, ib = S.render(m, variants["common_x"][1], qdb, qwb, i)[0], S.render(m, b2, qdb, qwb, i)[0]
        rec["floor"] = float(np.mean([float((ia[s, 0] - ib[s, 0]).abs().sum()) for s in slots]))
        out.append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"xswap_{name}.json").write_text(json.dumps(out))
    med = lambda k: float(np.median([o[k] for o in out]))
    print(f"== {name}: {len(out)} rows. Surrogate against Bmad: as is {med('as_is'):.3f} | each beam's own bunch offsets and sizes, no shape inside the bunch {med('own_x'):.3f} | "
          f"the same (Bmad's) horizontal phase space in both {med('common_x'):.3f} (two draws of it on one beam: {med('floor'):.3f})")
    print(f"   Bmad against measured: as is {med('as_is_meas'):.3f} | horizontal shape inside the bunch removed {med('common_x_meas'):.3f}")


if __name__ == "__main__":
    main()
