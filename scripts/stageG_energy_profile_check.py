"""Lattice only: Bmad's reference energy at the two wire scanners of Sergei's slide (WS11614 in LI11, WS19144 in LI19)
in our set-up (design reference + split L2: LI11 on crest, LI12-14 at one phase) at a few L2 vector-sum phases."""
import os
import yaml
import FACET2_S2E as qs
from twobunch_s2e_rl.sim import bmad as B
root = os.environ["FACET2_S2E_ROOT"]
tao = qs.initializeTao(filePath=root, autoLoadActiveFile=False, verbose=False)
names = [str(n) for n in tao.lat_list("*", "ele.name", flags="-no_slaves -array_out")]
ws = [n for n in names if n in ("WS11614", "WS19144")] or [n for n in names if "11614" in n or "19144" in n]
e = lambda: {n: round(tao.ele_gen_attribs(n)["P0C"] / 1e6, 1) for n in ws}
print("official lattice as loaded:", e())
base = yaml.safe_load(open(f"{root}/setLattice_configs/2024-10-14_twoBunch_baseline.yml"))
for phi in (-35.5, -38.5, -45.0):
    s, _ = B.design_reference(qs, tao, {**base, "L2PhaseSet": phi})
    print(f"baseline settings, all of L2 at {phi} deg:", e())
    sp = B.apply_l2_split(tao, phi, 4.5e9 - 0.335e9)
    print(f"  split L2 (LI11 on crest, LI12-14 at {sp['psi_deg']:.1f} deg), vector sum {phi} deg:", e())
