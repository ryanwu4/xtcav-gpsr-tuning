"""Stage D3: do the shots right after a TCAV sign flip bias the mean targets?

The targets keep, per (step, sign), the on-shots within +-0.2 deg of the step's median TCAV phase
(targets_real.select_shots); nothing is dropped by timing. Per run this reports:
  - the single-shot TV of each kept shot to the leave-one-out mean of its target, by the shot's
    position after the flip into its sign (1st, 2nd, ...);
  - how much each target changes when the first 1 or 2 shots after every flip are left out,
    next to the target's split-half noise floor.

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageD3_flip_check.py TEST_15668 E300_15671 E300_15673
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xtcav_gpsr_tuning import targets_real as T  # noqa: E402


def tv(a, b):
    return float(np.abs(a / a.sum() - b / b.sum()).sum())


def main():
    for name in sys.argv[1:]:
        ds, cls, steps, a, refs = T.load_dataset(name)
        sign_of = np.full(len(steps), "")
        sign_of[cls["ix_plus"]], sign_of[cls["ix_neg"]] = "plus", "neg"
        pos = np.zeros(len(steps), int)                    # shots since the flip into this sign
        for i in range(1, len(steps)):
            pos[i] = pos[i - 1] + 1 if sign_of[i] == sign_of[i - 1] else 0
        single, change, floors = [], {1: [], 2: []}, []
        for step in np.unique(steps[steps >= 1]):
            for sign in ("plus", "neg"):
                keep, _, _ = T.select_shots(cls, steps, step, sign, 0.2, 0.3, 5)
                fr = [(i, T.processed_frame(a, int(i), refs, int(step))) for i in keep]
                fr = [(i, f) for i, f in fr if f.sum() > 0]
                if len(fr) < 4:
                    continue
                p = pos[[i for i, _ in fr]]
                im = T.anchor_and_crop(np.stack([f for _, f in fr])).double().numpy()
                im /= im.sum(axis=(-2, -1), keepdims=True)
                tot = im.sum(0)
                single += [(p[j], tv(im[j], (tot - im[j]) / (len(im) - 1))) for j in range(len(im))]
                floors.append(0.5 * tv(im[0::2].mean(0), im[1::2].mean(0)))
                for k in (1, 2):
                    if (p >= k).sum() >= 3:
                        change[k].append((1 - (p >= k).mean(), tv(tot, im[p >= k].sum(0))))
        single = np.array(single)
        print(f"{name}: {len(single)} kept shots, median split-half floor {np.median(floors):.3f}")
        for lo, hi, lab in ((0, 0, "1st"), (1, 1, "2nd"), (2, 2, "3rd"), (3, 4, "4-5th"), (5, 10**6, "6th+")):
            m = (single[:, 0] >= lo) & (single[:, 0] <= hi)
            print(f"  {lab:5s} shot after a flip: n {m.sum():4d}, single-shot TV to the target {np.median(single[m, 1]):.3f}")
        for k, c in change.items():
            c = np.array(c)
            print(f"  without the first {k} after each flip ({100 * c[:, 0].mean():.0f}% of shots): "
                  f"target change TV median {np.median(c[:, 1]):.3f}, max {c[:, 1].max():.3f}", flush=True)


if __name__ == "__main__":
    main()
