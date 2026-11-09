"""Stage G (Ryan 11-08: would the from-scratch MFFF model gain from more training?): how far the MFFF fits' states sit
from the model's training rows, and whether its error vs Bmad grows with that distance.

Distance: nearest training-table row in the model's [0, 1] input frame (all 37 inputs; also the 13 injector and 24
linac + FF inputs alone), for each Bmad probe row (fitted and reset states of the BC20 and from-scratch MFFF models'
E331 fits). Reference: 400 random table rows to their nearest row in another group (groups are what the train /
validation split keeps apart). Error: |log(surrogate / Bmad)| of the drive and witness rms bunch length, from the
probes' moments_<model>.json (stageF_probe_moments.py). CPU only.

  PYTHONPATH=$PWD/src python scripts/stageG_training_coverage.py
"""
import json

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr

XG = "/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning"
TABLE = "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/xtcav24g_mfff_bc20_P4096_2026-11-06s.h5"
PROBES = (("s2e_probe_E331_gb", "cnf_g_bc20"), ("s2e_probe_E331_gb", "cnf_g_scratch"), ("s2e_probe_E331_gs", "cnf_g_scratch"))
LAUNCH = {"Q19851kG": -63.76368742523523, "Q19871kG": 42.49972197426665}

norm = json.load(open(f"{XG}/models/c_g_scratch_ema/norm.json"))
keys = list(norm["knob_keys"])
lo, hi = np.array(norm["knob_low"]), np.array(norm["knob_high"])
with h5py.File(TABLE, "r") as f:
    K = torch.tensor((f["knobs"][:].astype(np.float64) - lo) / (hi - lo))
    group = f["group"][:]


def probe_inputs(name):
    """[0, 1] inputs, point labels and injector key names of a probe's rows (as stageF_probe_moments.py maps them)."""
    pdir = f"{XG}/data/{name}"
    rows = json.load(open(f"{pdir}/probe.json"))["rows"]
    man = {r["idx"]: r for r in json.load(open(f"{pdir}/manifest.json"))}
    U = []
    for q in rows:
        r = man[q["idx"]]
        phys = {**LAUNCH, **r["injector"], **r["knobs"]}
        for d, (right, left) in {"S1ER_dkG": ("S1ERkG", "S1ELkG"), "S2ER_dkG": ("S2ERkG", "S2ELkG"),
                                 "S3ER_dkG": ("S3ERkG", "S3ELkG")}.items():
            phys.setdefault(d, phys.get(right, phys[left]) - phys[left])
        U.append((np.array([phys[k] for k in keys]) - lo) / (hi - lo))
    return np.array(U), np.array([q["point"] for q in rows]), set(man[rows[0]["idx"]]["injector"]), rows


def nearest(U, cols):
    return torch.cdist(torch.tensor(U)[:, cols], K[:, cols]).min(1).values.numpy()


_, _, inj_keys, _ = probe_inputs(PROBES[-1][0])
inj = [i for i, k in enumerate(keys) if k in inj_keys]
spaces = {"all": list(range(len(keys))), "injector": inj, "linac+FF": [i for i in range(len(keys)) if i not in inj]}

sel = np.random.default_rng(0).choice(len(K), 400, replace=False)
same = torch.tensor(group[sel][:, None] == group[None, :])
for nm, cols in spaces.items():
    d = torch.cdist(K[sel][:, cols], K[:, cols]).masked_fill(same, np.inf).min(1).values.numpy()
    print(f"reference, table row -> nearest other-group row, {nm:8s}: median {np.median(d):.2f}, p90 {np.percentile(d, 90):.2f}")
I = torch.tensor(np.unique(np.round(K[:, inj].numpy(), 6), axis=0))
dI = torch.cdist(I, I).fill_diagonal_(np.inf).min(1).values.numpy()
print(f"reference, {len(I)} distinct injector settings -> nearest other, injector: median {np.median(dI):.2f}, "
      f"p90 {np.percentile(dI, 90):.2f}")

for name, model in PROBES:
    U, pts, _, rows = probe_inputs(name)
    mo = json.load(open(f"{XG}/data/{name}/moments_{model}.json"))
    assert [r["idx"] for r in mo["rows"]] == [q["idx"] for q in rows]
    err = {b: np.array([abs(np.log(r["cnf"][b][0] / r["bmad"][b][0])) for r in mo["rows"]]) for b in ("drive", "witness")}
    d_all = nearest(U, spaces["all"])
    for p in np.unique(pts):
        m = pts == p
        dist = ", ".join(f"{nm} {np.median(nearest(U[m], cols)):.2f}" for nm, cols in spaces.items())
        print(f"{name} {model} {p:9s} n={m.sum()}: median distance {dist}; median |error| drive "
              f"{100 * np.median(err['drive'][m]):.1f} %, witness {100 * np.median(err['witness'][m]):.1f} %")
    print(f"  Spearman(distance, |error|): drive {spearmanr(d_all, err['drive'])[0]:+.2f}, "
          f"witness {spearmanr(d_all, err['witness'])[0]:+.2f}")
