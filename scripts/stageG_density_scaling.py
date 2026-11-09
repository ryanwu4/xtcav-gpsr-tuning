"""Stage G (Ryan 11-08: how much would denser Bmad training data help?): how fast the distance to the nearest training row
shrinks with more rows. Subsamples the from-scratch MFFF model's training table by group and tracks the median
nearest-row distance (model's [0, 1] inputs) of 400 held-out-group rows and of the Bmad probe rows (the two MFFF fits'
fitted and prior states), in all 37 inputs and in the injector / linac + FF inputs alone. Slope of log(distance) vs
log(rows) = -1/d_eff. Also the within-state correlation of the surrogate's bunch-length error with that distance.
CPU only.
  python scripts/stageG_density_scaling.py
"""
import json

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr

TABLE = "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/xtcav24g_mfff_bc20_P4096_2026-11-06s.h5"
LAUNCH = {"Q19851kG": -63.76368742523523, "Q19871kG": 42.49972197426665}
norm = json.load(open("models/c_g_scratch_ema/norm.json"))
keys = norm["knob_keys"]
lo, hi = np.array(norm["knob_low"]), np.array(norm["knob_high"])
with h5py.File(TABLE, "r") as f:
    K = (f["knobs"][:].astype(np.float64) - lo) / (hi - lo)
    grp = f["group"][:]


def probe_inputs(name):
    rows = json.load(open(f"data/{name}/probe.json"))["rows"]
    man = {r["idx"]: r for r in json.load(open(f"data/{name}/manifest.json"))}
    U = []
    for q in rows:
        r = man[q["idx"]]
        ph = {**LAUNCH, **r["injector"], **r["knobs"]}
        for d, (R, L) in {"S1ER_dkG": ("S1ERkG", "S1ELkG"), "S2ER_dkG": ("S2ERkG", "S2ELkG"),
                          "S3ER_dkG": ("S3ERkG", "S3ELkG")}.items():
            ph.setdefault(d, ph.get(R, ph[L]) - ph[L])
        U.append((np.array([ph[k] for k in keys]) - lo) / (hi - lo))
    return np.array(U), np.array([q["point"] for q in rows]), set(man[rows[0]["idx"]]["injector"])


rng = np.random.default_rng(0)
ug = np.unique(grp)
ref_groups = rng.choice(ug, 300, replace=False)
ref = rng.choice(np.where(np.isin(grp, ref_groups))[0], 400, replace=False)
pool_groups = np.setdiff1d(ug, ref_groups)
sets = {"held-out table rows": K[ref]}
for name in ("s2e_probe_E331_gb", "s2e_probe_E331_gs"):
    U, pts, inj_keys = probe_inputs(name)
    for p in np.unique(pts):
        sets[f"{name[-2:]} {'prior' if 'reset' in p else 'fitted'}"] = U[pts == p]
inj = [i for i, k in enumerate(keys) if k in inj_keys]
spaces = {"all": list(range(len(keys))), "injector": inj, "linac+FF": [i for i in range(len(keys)) if i not in inj]}

for sp, cols in spaces.items():
    out, Ns = {k: [] for k in sets}, []
    for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
        g = rng.permutation(pool_groups)[:max(1, int(round(frac * len(pool_groups))))]
        T = torch.tensor(K[np.isin(grp, g)][:, cols])
        Ns.append(len(T))
        for k, A in sets.items():
            out[k].append(float(np.median(torch.cdist(torch.tensor(A[:, cols]), T).min(1).values.numpy())))
    print(f"{sp}: rows {Ns}")
    for k, v in out.items():
        line = f"   {k:22s} median nearest-row distance {' '.join(f'{x:.3f}' for x in v)}"
        if min(v) > 0:
            s = np.polyfit(np.log(Ns), np.log(v), 1)[0]
            line += f"  slope {s:+.3f}" + (f" -> d_eff {-1 / s:.1f}" if s < 0 else "")
        print(line)
I, cnt = np.unique(np.round(K[:, inj], 6), axis=0, return_counts=True)
print(f"distinct injector settings {len(I)}, rows per setting median {int(np.median(cnt))}, max {int(cnt.max())}")

for name, model in (("s2e_probe_E331_gs", "cnf_g_scratch"), ("s2e_probe_E331_gb", "cnf_g_scratch"),
                    ("s2e_probe_E331_gb", "cnf_g_bc20")):
    U, pts, _ = probe_inputs(name)
    mo = json.load(open(f"data/{name}/moments_{model}.json"))
    d = torch.cdist(torch.tensor(U), torch.tensor(K)).min(1).values.numpy()
    for b in ("witness", "drive"):
        e = np.array([abs(np.log(r["cnf"][b][0] / r["bmad"][b][0])) for r in mo["rows"]])
        print(f"{name[-2:]} {model:13s} {b:7s}: within-state Spearman(distance, |error|) "
              + ", ".join(f"{p} {spearmanr(d[pts == p], e[pts == p])[0]:+.2f}" for p in np.unique(pts)))
