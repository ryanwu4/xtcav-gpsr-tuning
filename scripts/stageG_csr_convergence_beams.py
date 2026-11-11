"""Generate the Impact-T beams a CSR-convergence variant needs (its rows' injector point and the golden reference
point) without starting the Bmad rows, one process per beam.
  cd twobunch-s2e-rl/.worktrees/stageG_energyfb && PATH=$PATH:<bmad-qpad-dev>/bin PYTHONPATH=$PWD/src:$FACET2_S2E_ROOT/src \
    <bmad-qpad-20261023 python> <this file> s2e_csrconv_n1e6_b40"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import yaml

XG = Path(__file__).resolve().parents[1]
out = XG / "data" / sys.argv[1]
cfg = yaml.safe_load((out / "config.yaml").read_text())

from twobunch_s2e_rl.datagen import injector_campaign as IC
from twobunch_s2e_rl.sim import injector as sim_inj

rows = IC.build_manifest(cfg)
ref = sim_inj.pin_l0af_reference(out / "l0af_reference.json", out / "l0af_autophase")
golden_key = json.dumps(IC.injector_golden(IC.resolve_sweep_set(cfg["injector_sweep_set"])[0]), sort_keys=True)
pts = IC.injector_points(rows)
pts.setdefault(golden_key, json.loads(golden_key))
if __name__ == "__main__":
    with mp.Pool(len(pts), initializer=IC._init_worker, initargs=(cfg,)) as pool:
        for key, ok, wall, info in pool.imap_unordered(IC.impact_task, [(inj, ref) for inj in pts.values()]):
            print(f"{'ok' if ok else 'FAIL'} {wall / 60:.1f} min {key[:90]}", flush=True)
            if not ok:
                print(info[-600:])
