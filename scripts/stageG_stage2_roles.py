"""Role map (train / validation) for a merged table of stage 1 + broader-generation batches, so that every row keeps
the role it had in the smaller tables: rows named in --base keep their role; the remaining rows that are not held
out (the newly added batch) are split by split group, 10 % of the groups to validation (--seed). Held-out injector
points are the table's holdout rows and get no role (the trainer keeps them out; they are the test rows).

  python scripts/stageG_stage2_roles.py --table energyfb_stage1_2a_2b_mfff_P4096_2026-11-14 \
      --base energyfb_stage1_2a_mfff_P4096_2026-11-13 --tag with2ab_p512 --seed 20261114
-> twobunch-s2e-rl processed/<table>_roles.json and, for the stage-1 scoring scripts,
   processed/energyfb_stage1_mfff_P4096_2026-11-11_roles_<tag>.json (same content)
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

P = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed")
S1 = "energyfb_stage1_mfff_P4096_2026-11-11"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--base", required=True, help="table whose _roles.json the rows already seen keep")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    with h5py.File(P / f"{a.table}.h5") as f:
        names = str(f.attrs["campaigns"]).split(",")
        c, idx, g, hold, pk = (f[k][...] for k in ("campaign", "idx", "group", "holdout", "pair_key"))
    hold = hold.astype(bool)
    keys = np.array([f"{names[ci]}/{int(i)}" for ci, i in zip(c, idx)])
    base = json.loads((P / f"{a.base}_roles.json").read_text())["roles"]
    roles = {k: base[k] for k in keys[~hold] if k in base}
    assert not any(k in base for k in keys[hold]), "a held-out row has a role in the base map"
    new = ~hold & ~np.isin(keys, list(roles))
    gf = np.unique(g[new])
    assert not set(gf) & set(np.unique(g[~new])), "a new split group also holds old or held-out rows"
    val_g = set(np.random.default_rng(a.seed).choice(gf, size=round(0.1 * len(gf)), replace=False).tolist())
    roles.update({k: ("val" if gg in val_g else "train") for k, gg in zip(keys[new], g[new])})
    r = np.array([roles.get(k, "") for k in keys])
    assert ((r == "") == hold).all()
    two = [k for k, n in zip(*np.unique(pk[pk >= 0], return_counts=True)) if n == 2]
    assert all(len(set(r[pk == k])) == 1 for k in two), "a pair is split between roles"
    src = (f"{', '.join(names)}: rows of {a.base}_roles.json keep their roles; the other rows: 10 % of the non-held-out split groups as "
           f"validation (seed {a.seed}), the rest train; held-out injector points are the table's holdout rows")
    for out in (P / f"{a.table}_roles.json", P / f"{S1}_roles_{a.tag}.json"):
        out.write_text(json.dumps({"source": src, "roles": roles}))
    for ci, nm in enumerate(names):
        m = c == ci
        print(f"{nm}: train {int(((r == 'train') & m).sum())}, validation {int(((r == 'val') & m).sum())}, held out {int((hold & m).sum())}")
    print(f"train rows {int((r == 'train').sum())} ({int((r == 'train').sum()) // 64} steps per epoch at batch 64); pairs: train "
          f"{sum((r[pk == k] == 'train').all() for k in two)}, validation {sum((r[pk == k] == 'val').all() for k in two)}")


if __name__ == "__main__":
    main()
