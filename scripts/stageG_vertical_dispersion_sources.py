"""How much vertical dispersion a BC20 sextupole's vertical offset or a final-focus vertical corrector puts on the four
BPMs ahead of the spectrometer dipole (3156 = M5FF, 3218 = M0EX, 3265 = M1EX, 3315 = M2EX) and on the dump screen
(lattice DTOTR), in the S2E lattice with the E331 06:40 final-focus and spectrometer quads (docs/stageG_log.md 11-18 17:16).

Tao's dispersion about the actual orbit: a sextupole offset by y0 is a skew quad k2 L y0 that turns the chicane's
horizontal dispersion into a vertical kick; a corrector kick is chromatic by itself and steers the beam off axis in the
quads behind it. Corrector sign as the S2E sets it (BL_KICK = kG.m / 10).
Then: which amounts reproduce the four BPM dispersions measured from the 05-01 shot jitter (E331 medians,
results/stageG/anchor/screen_dispersion_jitter.json), and what the fitted states of the E331 fits predict there.

  FACET2_LATTICE is set here; run in the Bmad env:
  /home/rwu4/miniconda3/envs/bmad-qpad-20261023-clean/bin/python scripts/stageG_vertical_dispersion_sources.py
-> results/stageG/anchor/vertical_dispersion_sources.txt
"""
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = str(REPO.parent / "twobunch-s2e-rl" / ".worktrees" / "FACET2-S2E_361671f_noL1XFwake")
os.environ["FACET2_LATTICE"] = ROOT
from pytao import Tao  # noqa: E402

BRHO = 333.564
QUADS = {"Q5FF": (-72.19, 0.4609), "Q4FF": (-81.25, 0.7142), "Q3FF": (99.23, 0.7142), "Q2FF": (125.98, 0.7142), "Q1FF": (-234.51, 0.7142),
         "Q0FF": (125.98, 0.7142), "Q0D": (-87.70, 1.0), "Q1D": (168.05, 1.0), "Q2D": (-114.21, 1.0)}      # kG, length [m]
WHERE = ["M5FF", "M0EX", "M1EX", "M2EX", "DTOTR"]
SEXT = ("S1EL", "S2EL", "S2ER", "S1ER")
CORR = ("YC1FF", "YC2FF")
FITS = ("E331_H_long_newpriors_L1m3", "E331_H_long_corr0", "E331_H_long_under", "E331_H_long_under_sub05", "E331_H_long_limits")
SIGMA_OFFSET_MM = 0.75


def main():
    tao = Tao(f"-init {ROOT}/bmad/models/f2_elec/tao_transverseWakesOn.init -noplot")
    for q, (kg, L) in QUADS.items():
        tao.cmd(f"set ele {q} k1 = {kg / BRHO / L}")

    def read():
        out = {}
        for l in tao.cmd("show lat -no_label_lines -attribute eta_y " + ",".join(WHERE)):
            p = l.split()
            if len(p) >= 5 and p[1] in WHERE:
                out[p[1]] = 1e3 * float(p[-1])
        return np.array([out[w] for w in WHERE])

    base = read()
    resp = {}
    for s in SEXT:
        tao.cmd(f"set ele {s} y_offset = 1e-3")
        resp[s] = read() - base
        tao.cmd(f"set ele {s} y_offset = 0")
    for c in CORR:
        tao.cmd(f"set ele {c} bl_kick = {0.01 / 10}")
        resp[c] = read() - base
        tao.cmd(f"set ele {c} bl_kick = 0")
    lines = [f"dipole's own dispersion at the screen {base[-1]:.1f} mm; change of vertical dispersion [mm]:",
             "                               BPM 3156   3218   3265   3315   screen"]
    for k, v in resp.items():
        lines.append(f"  {k + (' y offset, per mm' if k in SEXT else ', per 0.01 kG.m'):28s} " + " ".join(f"{x:+7.1f}" for x in v))
    jit = json.loads((REPO / "results" / "stageG" / "anchor" / "screen_dispersion_jitter.json").read_text())
    meas = np.array([np.median([v[f"BPMS_LI20_{b}_Y"][0] for k, v in jit.items() if k.startswith("E331_1")]) for b in (3156, 3218, 3265, 3315)])
    lines += ["", "measured, 05-01 shot jitter:   " + " ".join(f"{x:+7.1f}" for x in meas), "", "amounts that reproduce the four BPM values (least squares):"]
    for combo in (("S2ER",), ("S1ER",), ("S1EL",), ("S2EL",), ("YC1FF",), ("YC2FF",), ("S2EL", "S2ER"), ("S1EL", "S1ER"), ("S2ER", "S1ER"), ("YC1FF", "YC2FF"), ("S2ER", "YC1FF")):
        A = np.stack([resp[c][:4] for c in combo], 1)
        x, *_ = np.linalg.lstsq(A, meas, rcond=None)
        r = meas - A @ x
        amt = ", ".join(f"{c} {v:+.2f} mm" if c in SEXT else f"{c} {0.01 * v:+.3f} kG.m" for c, v in zip(combo, x))
        lines.append(f"  {amt:42s} residual rms {np.sqrt(np.mean(r ** 2)):4.1f} mm (signal {np.sqrt(np.mean(meas ** 2)):.1f}); at the screen {sum(v * resp[c][4] for c, v in zip(combo, x)):+6.1f} mm")
    lines += ["", "what the fitted states predict (linear in the amounts):"]
    for tag in FITS:
        f = min(json.loads((REPO / "results" / "stageE" / "fits" / f"{tag}.json").read_text())["fits"], key=lambda q: q["final_img_loss"])
        amt = {s: SIGMA_OFFSET_MM * f["pulls"]["E331"][f"{s}_yOffset"] for s in SEXT}
        amt.update({c: f["ff"]["E331"][f"{c}kG"]["value"] / 0.01 for c in CORR})
        tot = sum(v * resp[k] for k, v in amt.items())
        lines.append(f"  {tag:28s} " + ", ".join(f"{k} {v:+.2f} mm" if k in SEXT else f"{k} {0.01 * v:+.4f}" for k, v in amt.items()))
        lines.append("      BPMs " + " ".join(f"{x:+7.1f}" for x in tot[:4]) + f"   screen {tot[4]:+6.1f} mm (sextupoles {sum(amt[s] * resp[s][4] for s in SEXT):+.1f}, correctors {sum(amt[c] * resp[c][4] for c in CORR):+.1f})")
    txt = "\n".join(lines)
    print(txt)
    (REPO / "results" / "stageG" / "anchor" / "vertical_dispersion_sources.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
