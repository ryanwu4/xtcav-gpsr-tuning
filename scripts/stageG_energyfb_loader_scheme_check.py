"""Is our energy feedback the same for the beam as the FACET2-S2E DAQ loader's (KirikaUeno/FACET2-S2E reorganized
bca9b04: edit_energy_based_on_beam_all + fixMagnetFields + treat_dipoles)? One row of a feedback probe re-tracked the
loader's way, with the SAME section scales our feedback found for that row:
  loader's way   the scales go into the cavities' GRADIENT (L0BF: VOLTAGE), so Bmad's reference moves (P0C ends ~1.3 %
                 above the beam at BC20); quads / sextupoles / octupoles / kickers are field_master = T at their
                 design-energy fields; every bend gets DB_FIELD so that its field is the one saved at the design
                 energies; apertures off; one pass, no split at BEGBC20.
  ours           GRADIENT_ERR (P0C and every K stay), apertures on, final pass split at BEGBC20.
ISR fluctuations are off in both. Output: data/<out>/sample_<idx>.json, same format as the probe's.

  cd twobunch-s2e-rl/.worktrees/stageG_energyfb && FACET2_S2E_ROOT=<lattice root of the probe> \
    PYTHONPATH=$PWD/src:$FACET2_S2E_ROOT/src python <this file> s2e_efbval6_cavity 249
"""
import json
import shutil
import sys
from pathlib import Path

import yaml

XG = Path(__file__).resolve().parents[1]
probe, idx = sys.argv[1], int(sys.argv[2])
SRC = XG / "data" / probe
out = XG / "data" / f"s2e_loaderscheme_{probe.split('_')[1]}_{idx}"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for f in ("manifest.json", "l0af_reference.json"):
    shutil.copy(SRC / f, out / f)
shutil.copytree(SRC / "beams", out / "beams")
cfg = yaml.safe_load((SRC / "config.yaml").read_text())
cfg.update({"output_dir": str(out), "name": out.name, "n_workers": 1})
ours = json.loads((SRC / f"sample_{idx:05d}.json").read_text())
scales = {s: v["scale"] for s, v in ours["energy_feedback"]["sections"].items()}

from twobunch_s2e_rl.datagen import injector_campaign as IC
from twobunch_s2e_rl.sim import bmad as B
from twobunch_s2e_rl.sim import injector as sim_inj
from FACET2_S2E.simulators.bmad.lattice.linac import matchStringWrapper

KINDS = ("quadrupole", "sextupole", "octupole", "hkicker", "vkicker", "kicker")
CHECK = ("BX0FBEG", "BC11CBEG", "ENDL2F", "ENDL3F_2")


def loader_scheme(qs, tao, s2e_root, settings, points, *, n_in, save_beams_at=(), out_prefix=None, random_seed=None, **kw):
    tao.cmd("set bmad_com radiation_fluctuations_on = F")
    settings, ref = B.design_reference(qs, tao, settings)
    split = B.apply_l2_split(tao, float(settings["L2PhaseSet"]), float(settings["L2EnergyOffset"]) + 4.5e9 - 0.335e9)
    p0c = lambda: {e: float(tao.ele_gen_attribs(e)["P0C"]) for e in CHECK}
    rec = {"scales": scales, "p0c_design_eV": p0c()}
    for kind in KINDS:                                           # fixMagnetFields
        if len(tao.lat_list(f"{kind}::*", "ele.name", flags="-no_slaves")):
            tao.cmd(f"set ele {kind}::* field_master = T")
    bends = [str(n) for n in tao.lat_list("sbend::*", "ele.name", flags="-no_slaves -array_out")]
    saved = {b: float(tao.ele_gen_attribs(b)["B_FIELD"]) for b in bends}       # save_dipoles at the design energies
    k1 = {q: float(tao.ele_gen_attribs(q)["B1_GRADIENT"]) for q in ("Q11301", "Q5FF")}
    tao.cmd("set global lattice_calc_on = F")                     # the feedback's result, the loader's way
    a = tao.ele_gen_attribs("L0BF")
    tao.cmd(f"set ele L0BF VOLTAGE = {float(a['VOLTAGE']) * scales['L0B']!r}")
    for sec in ("L1", "L2", "L3"):
        for n in map(str, matchStringWrapper(tao, sec)):
            tao.cmd(f"set ele {n} GRADIENT = {float(tao.ele_gen_attribs(n)['GRADIENT']) * scales[sec]!r}")
    tao.cmd("set global lattice_calc_on = T")
    # treat_dipoles; apertures off first, as in the loader's Tao: the single-particle orbit (on the moved reference,
    # up to 3 % off the bends' energy) would otherwise be lost while the bends are set one by one
    tao.cmd("set bmad_com aperture_limit_on = F")
    now = {b: float(tao.ele_gen_attribs(b)["B_FIELD"]) for b in bends}
    tao.cmd("set global lattice_calc_on = F")
    for b in bends:
        tao.cmd(f"set ele {b} DB_FIELD = {saved[b] - now[b]!r}")
    tao.cmd("set global lattice_calc_on = T")
    rec["p0c_after_eV"] = p0c()
    rec["quad_field_kept"] = {q: (k1[q], float(tao.ele_gen_attribs(q)["B1_GRADIENT"])) for q in k1}
    rec["B1LE_field"] = {"saved": saved.get("B1LE"), "B_FIELD": float(tao.ele_gen_attribs("B1LE")["B_FIELD"]),
                         "DB_FIELD": float(tao.ele_gen_attribs("B1LE")["DB_FIELD"])}
    if random_seed is not None:
        tao.cmd(f"set global random_seed = {int(random_seed)}")
    print("loader scheme:", json.dumps(rec, default=float)[:900], flush=True)
    qs.trackBeam(tao, str(s2e_root), **settings)
    record = {"specs": {}, "l2_split": split, "loader_scheme": rec, "reference": ref}
    for ele in points:
        B._record_point(qs, tao, ele, record, save_beams_at, out_prefix, n_in)
    return record


B.track = loader_scheme
rows = IC.build_manifest(cfg)
ref = sim_inj.pin_l0af_reference(out / "l0af_reference.json", out / "l0af_autophase")
golden_key = json.dumps(IC.injector_golden(IC.resolve_sweep_set(cfg["injector_sweep_set"])[0]), sort_keys=True)
IC._init_worker(cfg)
pts = IC.injector_points(rows)
pts.setdefault(golden_key, json.loads(golden_key))
ref_info = json.loads((IC._beam_dir(pts[golden_key], ref) / "injector_info.json").read_text())
row = [r for r in rows if r["idx"] == idx][0]
src_row = [r for r in json.loads((SRC / "manifest.json").read_text()) if r["idx"] == idx][0]
assert row["knobs"] == src_row["knobs"], "manifest row differs from the probe's"
print(IC.bmad_task((row, ref, ref_info)))
