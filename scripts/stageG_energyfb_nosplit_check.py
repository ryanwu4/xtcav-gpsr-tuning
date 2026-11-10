"""Does our cavity feedback still need the split final pass at BEGBC20? One row of a feedback probe re-tracked with
CAVITY_SPLIT_AT = None (one final pass with the GRADIENT_ERR corrections left on through BC20), everything else as the
probe. On Bmad 20250811 this blows the beam up in BC20's first bend (1-D CSR); run it on the newer build to see.
  cd twobunch-s2e-rl/.worktrees/stageG_energyfb && <env as the probe's runner> python <this file> <probe> <idx>
-> data/s2e_nosplit_<probe tag>_<idx>/sample_<idx>.json"""
import json
import shutil
import sys
from pathlib import Path

import yaml

XG = Path(__file__).resolve().parents[1]
probe, idx = sys.argv[1], int(sys.argv[2])
SRC = XG / "data" / probe
out = XG / "data" / f"s2e_nosplit_{probe.split('_')[1]}_{idx}"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for f in ("manifest.json", "l0af_reference.json"):
    shutil.copy(SRC / f, out / f)
shutil.copytree(SRC / "beams", out / "beams")
cfg = yaml.safe_load((SRC / "config.yaml").read_text())
cfg.update({"output_dir": str(out), "name": out.name, "n_workers": 1})

from twobunch_s2e_rl.datagen import injector_campaign as IC
from twobunch_s2e_rl.sim import bmad as B
from twobunch_s2e_rl.sim import injector as sim_inj

B.CAVITY_SPLIT_AT = None
rows = IC.build_manifest(cfg)
ref = sim_inj.pin_l0af_reference(out / "l0af_reference.json", out / "l0af_autophase")
golden_key = json.dumps(IC.injector_golden(IC.resolve_sweep_set(cfg["injector_sweep_set"])[0]), sort_keys=True)
IC._init_worker(cfg)
pts = IC.injector_points(rows)
pts.setdefault(golden_key, json.loads(golden_key))
ref_info = json.loads((IC._beam_dir(pts[golden_key], ref) / "injector_info.json").read_text())
row = [r for r in rows if r["idx"] == idx][0]
print(IC.bmad_task((row, ref, ref_info)))
