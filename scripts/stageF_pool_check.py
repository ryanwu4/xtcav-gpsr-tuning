"""Stage F pooled table check (before training): the old rows of the pooled 39-knob table must be the reference
37-knob table's rows (c_b3w2's training table) re-expressed in the new frame, and nothing else.

  - same row order, campaigns, idx, masks, transmissions, split groups, holdout flags, pair keys
  - identical particle subsamples (same preprocess RNG stream; the new campaign is appended last)
  - shared knobs equal; both pulse lengths d1 = d2 = the old sigma_t_ps; Q6EkG = -142.271
  - the old rows keep their train / val roles under the ftc_s0 role map (so val metrics compare with c_b3w2)
  - new rows: count, holdout, blocks, densities, and knobs inside the frame

  python scripts/stageF_pool_check.py --table <pooled>.h5 --ref <c_b3w2 table>.h5 [--no-split]
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

D1, D2 = "distgen:t_dist:dists:d1:sigma_t:value", "distgen:t_dist:dists:d2:sigma_t:value"
SAME = ("idx", "campaign", "drive_present", "witness_viable", "drive_density", "witness_density", "drive_frac",
        "witness_frac", "group", "holdout", "pair_key", "pair_ref", "block", "linac_id", "injector_golden")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--role-map", default="/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/role_map_ftc_s0_2026-10-16.json")
    ap.add_argument("--n-parts", type=int, default=300, help="rows whose particles are compared")
    ap.add_argument("--no-split", action="store_true", help="skip the train/val role check (loads both tables)")
    a = ap.parse_args()
    bad = []
    nt, nr = json.loads(Path(a.table.replace(".h5", "_norm.json")).read_text()), \
        json.loads(Path(a.ref.replace(".h5", "_norm.json")).read_text())
    kt, kr = nt["knob_keys"], nr["knob_keys"]
    with h5py.File(a.table) as T, h5py.File(a.ref) as R:
        ct, cr = T.attrs["campaigns"].split(","), R.attrs["campaigns"].split(",")
        if ct[:len(cr)] != cr:
            sys.exit(f"campaign order differs: {ct} vs {cr}")
        n = len(R["idx"])
        print(f"table {len(T['idx'])} rows ({len(ct)} campaigns, {len(kt)} knobs); ref {n} rows ({len(kr)} knobs)")
        for k in SAME:
            if k in R and not np.array_equal(T[k][:n], R[k][...]):
                bad.append(f"{k} differs on old rows ({int((T[k][:n] != R[k][...]).sum())} rows)")
        K, KR = T["knobs"][...], R["knobs"][...]
        for j, k in enumerate(kr):
            if k in kt and not np.array_equal(K[:n, kt.index(k)], KR[:, j]):
                bad.append(f"knob {k} differs on old rows")
        s = KR[:, kr.index("sigma_t_ps")]
        for k in (D1, D2):
            if not np.array_equal(K[:n, kt.index(k)], s):
                bad.append(f"{k} != old sigma_t_ps")
        if not np.allclose(K[:n, kt.index("Q6EkG")], -142.271, rtol=1e-6):
            bad.append("Q6EkG not held at -142.271 on old rows")
        rows = np.sort(np.random.default_rng(0).choice(n, min(a.n_parts, n), replace=False))
        for b in ("drive_parts", "witness_parts"):
            if not np.array_equal(T[b][rows], R[b][rows]):
                bad.append(f"{b} differ on old rows (sample of {len(rows)})")
        new = np.arange(n, len(T["idx"]))
        lo, hi = np.array(nt["knob_low"]), np.array(nt["knob_high"])
        Kn = K[new].astype(np.float64)
        tol = 1e-6 * (hi - lo)
        oob = ((Kn < lo - tol) | (Kn > hi + tol)).any(1)
        codes = T.attrs["block_codes"].split(",")
        blk = T["block"][new]
        print(f"new rows: {len(new)}; holdout {int(T['holdout'][new].sum())}; drive-density {int(T['drive_density'][new].sum())}, "
              f"witness-density {int(T['witness_density'][new].sum())}; blocks "
              + ", ".join(f"{codes[c] or 'none'} {int((blk == c).sum())}" for c in np.unique(blk))
              + f"; out of frame {int(oob.sum())}")
        for k in ("L2PhaseSet", D1, D2, "Q6EkG", "distgen:t_dist:dists:d2:avg_t:value"):
            v = K[new, kt.index(k)]
            print(f"  {k}: {v.min():.4g} .. {v.max():.4g}")
        if oob.any():
            bad.append(f"{int(oob.sum())} new rows outside the frame")
    if not a.no_split:
        from twobunch_cnf.dataset import TwoBunchFlowDataModule
        roles = json.loads(Path(a.role_map).read_text())["roles"]

        def split(path):
            dm = TwoBunchFlowDataModule(processed_h5=path, split="group", orig_split=roles)
            dm.setup()
            return set(dm.train.indices), set(dm.val.indices), set(dm.test.indices)

        (tt, tv, ts), (rt, rv, rs) = split(a.table), split(a.ref)
        old = set(range(n))
        if tt & old != rt or tv & old != rv or ts & old != rs:
            bad.append("old rows change train/val/test role")
        nn = set(range(n, n + len(new)))
        print(f"split: old rows train {len(rt)} / val {len(rv)} / test {len(rs)} (unchanged: {tt & old == rt and tv & old == rv}); "
              f"new rows train {len(tt & nn)} / val {len(tv & nn)} / test {len(ts & nn)}")
    print("POOL CHECK " + ("FAILED:\n  " + "\n  ".join(bad) if bad else "OK"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
