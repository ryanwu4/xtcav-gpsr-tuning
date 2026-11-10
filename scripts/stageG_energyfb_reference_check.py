"""Lattice-only check of twobunch_s2e_rl.sim.bmad.design_reference (stageG-energyfb): the reference momentum at the
four feedback points, the field-set DL10 quads' K1 and the optics mismatch against the official lattice (as loaded,
before setLattice), for L0B phases -15 / -10 / -17 deg with the 2024-10-14 baseline settings and the split L2.

  cd twobunch-s2e-rl/.worktrees/stageG_energyfb && FACET2_S2E_ROOT=<FACET2-S2E 361671f> \
    PYTHONPATH=$PWD/src:$FACET2_S2E_ROOT/src python <this file>
"""
import os

import numpy as np
import yaml

import FACET2_S2E as qs
from twobunch_s2e_rl.sim import bmad as B

root = os.environ["FACET2_S2E_ROOT"]
tao = qs.initializeTao(filePath=root, autoLoadActiveFile=False, verbose=False)
PTS = ["BX0FBEG", "ENDDL10", "BC11CBEG", "ENDL2F", "BEGBC14_1", "ENDL3F_2", "BEGBC20"]
QUADS = ["QA10361", "QE10425", "QE10441", "QE10511", "QE10525", "Q11301", "Q5FF"]


def snap():
    d = {}
    for n in PTS:
        t = tao.ele_twiss(n)
        d[n] = {k: t[k] for k in ("beta_a", "alpha_a", "beta_b", "alpha_b", "eta_x", "etap_x")}
        d[n]["P0C"] = tao.ele_gen_attribs(n)["P0C"]
    d["K1"] = {q: tao.ele_gen_attribs(q)["K1"] for q in QUADS}
    return d


def bmag(b0, a0, b1, a1):
    return 0.5 * (b0 * (1 + a1**2) / b1 - 2 * a0 * a1 + b1 * (1 + a0**2) / b0)


gold = snap()
base = yaml.safe_load(open(f"{root}/setLattice_configs/2024-10-14_twoBunch_baseline.yml"))
base.update({"Q19851kG": -63.76368742523523, "Q19871kG": 42.49972197426665, "symmetricSextupoleStrengths": False})
print("official lattice P0C [MeV]:", {n: round(gold[n]["P0C"] / 1e6, 3) for n in PTS})
for phase, phi_eq in ((-15.0, -37.0), (-10.0, -30.0), (-17.0, -45.0)):
    s, rec = B.design_reference(qs, tao, {**base, "L0BPhaseSet": phase, "L1EnergyOffset": 2.0e6, "L3EnergyOffset": 11.7e6})
    split = B.apply_l2_split(tao, phi_eq, float(s["L2EnergyOffset"]) + 4.5e9 - 0.335e9)
    r = snap()
    print(f"L0B {phase:+.0f} deg, L2 phi_eq {phi_eq:+.0f}: offsets-0 P0C(BX0FBEG) {rec['p0c_BX0FBEG_offsets0_eV'] / 1e6:.3f}, "
          f"L0BEnergyOffset {rec['L0BEnergyOffset_V'] / 1e6:+.3f} MV, L0BF {rec['L0BF_voltage_V'] / 1e6:.3f} MV")
    print("   P0C - official [keV]:", {n: round((r[n]["P0C"] - gold[n]["P0C"]) / 1e3, 1) for n in PTS})
    print("   K1 / official:", {q: round(r["K1"][q] / gold["K1"][q], 5) for q in QUADS})
    print("   BMAG x / y:", {n: (round(bmag(gold[n]["beta_a"], gold[n]["alpha_a"], r[n]["beta_a"], r[n]["alpha_a"]), 4),
                                 round(bmag(gold[n]["beta_b"], gold[n]["alpha_b"], r[n]["beta_b"], r[n]["alpha_b"]), 4))
                             for n in ("ENDDL10", "BC11CBEG", "BEGBC14_1", "BEGBC20")},
          "| max |eta_x| mm:", round(1e3 * max(abs(r[n]["eta_x"]) for n in PTS), 4))
