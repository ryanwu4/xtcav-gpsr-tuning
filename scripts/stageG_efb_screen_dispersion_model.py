"""Effective vertical dispersion at the model's screen (slope of y on DTOTR2 against the relative energy of the same
particles at MFFF, surrogate beam tracked through the fit's segment) for fitted E331 states, and the part that the
fitted sextupole vertical offsets and FF vertical correctors carry (docs/stageG_log.md 11-18 17:16).

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    python scripts/stageG_efb_screen_dispersion_model.py results/stageE/fits/E331_H_long_under.json ...
For each fit: the fitted state, and the same state with (a) the four sextupole y offsets, (b) the two vertical FF
correctors, (c) both set to zero. Energy scale nu_y not applied (it multiplies the image axis afterwards; printed).
-> results/stageG/anchor/screen_dispersion_model.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SEXT_Y = ("S1EL_yOffset", "S2EL_yOffset", "S2ER_yOffset", "S1ER_yOffset")
YCORR = ("YC1FFkG", "YC2FFkG")


@torch.no_grad()
def dispersion(m, rows, zero_cols=()):
    """Median (min, max) over rows of d y(screen) / d delta(MFFF) [mm]; zero_cols: surrogate inputs held at the base row."""
    eta = []
    for s in range(0, len(rows), 16):
        r = rows[s:s + 16]
        k = m.knobs()[r]
        for c in zero_cols:
            k[:, c] = m.base[r, c].to(k.dtype)
        beam, _, _ = m._beam(k, r)
        out = m._track(beam, 0.0, 0.0)
        p0, p1 = beam.particles.cpu().numpy(), out.particles.cpu().numpy()
        eta += [np.polyfit(p0[j, :, 5], p1[j, :, 2], 1)[0] for j in range(len(r))]
    return 1e3 * np.median(eta), 1e3 * np.min(eta), 1e3 * np.max(eta)


def zero_correctors(m):
    """Raw ff_pull that puts the two vertical FF correctors at 0 (other FF settings as fitted)."""
    raw = m.ff_pull.detach().clone()
    keys = list(m.ff_keys)
    for k in YCORR:
        j = keys.index(k)
        p, bb = float(-m.ff_base[j] / m.ff_sigma[j]), float(m.ff_bound[j])
        raw[j] = p if not np.isfinite(bb) else bb * np.arctanh(np.clip(p / bb, -0.999, 0.999))
    return raw


def main():
    lines = []
    for fit_json in sys.argv[1:]:
        d = json.loads(Path(fit_json).read_text())
        F.configure_from_fit(d)
        F.N_PARTICLES = 8192
        _, _, models, tgts, metas, _ = F.make_models(["E331"], "A", "win", "cuda")
        f = min(d["fits"], key=lambda q: q["final_img_loss"])
        F.load_state(models, f["state"])
        m, t = models[0], tgts[0]
        has = t["images"].sum(dim=(-2, -1)) > 0
        rows = [i for i in range(m.base.shape[0]) if bool(has[:, i].any())][::3]
        cols = [list(m.s.norm["knob_keys"]).index(k) for k in SEXT_Y]
        with torch.no_grad():
            pulls = {k: float(v) for k, v in f["pulls"]["E331"].items()}
            ff = {k: v["value"] for k, v in f["ff"]["E331"].items()}
            lines.append(f"{d['tag']}: energy scale {float(torch.exp(m.log_nu_y)):.3f}; sextupole y offsets [mm] "
                         + ", ".join(f"{k[:4]} {0.75 * pulls[k]:+.2f}" for k in SEXT_Y) + "; " + ", ".join(f"{k[:5]} {ff[k]:+.4f} kG.m" for k in YCORR))
            full = dispersion(m, rows)
            lines.append(f"   fitted state                         {full[0]:6.1f} mm (rows {full[1]:.0f} .. {full[2]:.0f})")
            f0 = m.ff_pull.detach().clone()
            for label, zs, zc in (("sextupole y offsets at 0", True, False), ("vertical FF correctors at 0", False, True), ("both at 0", True, True)):
                m.ff_pull.copy_(zero_correctors(m) if zc else f0)
                e = dispersion(m, rows, cols if zs else ())
                lines.append(f"   {label:36s} {e[0]:6.1f} mm   (fitted minus this: {full[0] - e[0]:+5.1f} mm)")
            m.ff_pull.copy_(f0)
        print("\n".join(lines[-5:]), flush=True)
    (REPO / "results" / "stageG" / "anchor" / "screen_dispersion_model.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
