"""Stage G (Ryan 11-05: accept the FF aperture losses, track the rate): per BC20-block row, the macroparticles lost
between MFFF and XTCAVF (Bmad apertures; the Cheetah stretch has none), as a fraction of the beam at MFFF, overall
and by the row's sextupole region / mover range.  python scripts/stageG_ff_losses.py [campaign dir]"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/bc20_2026-11-05"
man = {r["idx"]: r for r in json.load(open(f"{d}/manifest.json"))}
f, by = [], defaultdict(list)
for js in glob.glob(f"{d}/sample_*[0-9].json"):
    r = json.load(open(js))
    sp = r.get("specs", {})
    if not r.get("success") or "MFFF" not in sp or "XTCAVF" not in sp:
        continue
    m, x = sp["MFFF"]["n_live_total"], sp["XTCAVF"]["n_live_total"]
    fr = (m - x) / m if m else np.nan
    f.append(fr)
    row = man[r["idx"]]
    by[(row["sextupole_region"], row["mover_range"])].append(fr)
f = np.array(f)
print(f"{len(f)} rows: FF loss fraction median {np.median(f):.2e}, mean {f.mean():.2e}, 95 % {np.percentile(f, 95):.2e}, "
      f"max {f.max():.2e}; rows with any loss {np.mean(f > 0):.2f}, > 1e-3 {np.mean(f > 1e-3):.3f}, > 1e-2 {np.mean(f > 1e-2):.3f}")
for k, v in sorted(by.items()):
    v = np.array(v)
    print(f"  {k[0]:8s} {k[1]:4s} n {len(v):4d}  mean {v.mean():.2e}  any {np.mean(v > 0):.2f}  > 1e-3 {np.mean(v > 1e-3):.3f}")
