"""Stage-D2: real target variants that differ ONLY in the off-shot
row-distortion correction applied to the real frames (E300_15673 by default;
--dataset builds the same for the other 2026-04-15 scans, Stage D3).

  deployed  the Stage D targets (results/stageD/15673/targets.npz): per-step
            references from the deployed classifier's ix_off, which the 08-07
            audit found 87% streaked (348/400 shots at 82-98% amplitude)
  clean     references from amplitude-gated true-off shots (amp < 1), pooled
            over ±2 steps exactly like the off targets (1-5 clean shots per step
            otherwise), global clean average as the fallback
  none      no row correction at all (for the 'neither side' arm)

Everything else is build_targets verbatim. CPU, slac-rl:

  PYTHONPATH=$PWD/src MPLBACKEND=Agg python scripts/build_targets_variants.py --variant clean \
    [--dataset E300_15671] [--settle-s 1.0] [--min-streak-frac 0.6 (default; 0 = earlier targets)]

-> results/stageD2/15673/targets_rowref_<variant>.npz for E300_15673,
   results/stageD3/<number>/targets_rowref_<variant>.npz for the others
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from xtcav_gpsr_tuning import targets_real as tr  # noqa: E402

OUT = REPO / "results" / "stageD2" / "15673"


def clean_refs(a, cls, steps_per_shot, pool=2, off_amp_max=1.0):
    xtcav, _ = tr._import_deployed()
    amp = np.asarray(cls["amp"], float)
    # amp < off_amp_max directly: identical to ix_off & amp < max on runs with on-shots, and it also
    # works on an all-off run (E331_16035), where the classifier finds no on-amplitude and no ix_off
    clean = np.where(amp < off_amp_max)[0]

    def ref(inds, step):
        frames = [np.asarray(a.get_image(int(i)).data, float) for i in inds]
        frames = [f for f in frames if f.sum() > 0]
        avg = np.mean(frames, axis=0)
        return {"off_avg": avg, "distortion_px": xtcav.fit_row_distortion(avg),
                "n_used": len(frames), "step_idx": step}

    refs = {None: ref(clean, None)}
    for step in np.unique(steps_per_shot[steps_per_shot >= 0]):
        sel = clean[np.abs(steps_per_shot[clean] - step) <= pool]
        if sel.size:
            refs[int(step)] = ref(sel, int(step))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["clean", "none"], required=True)
    ap.add_argument("--dataset", default="E300_15673")
    ap.add_argument("--settle-s", type=float, default=0.0,
                    help="also drop on-shots less than this many seconds after the TCAV phase slew")
    ap.add_argument("--min-streak-frac", type=float, default=0.6,
                    help="drop on-shots streaked less than this fraction of their target's median "
                         "(default 0.6 from 2026-11-02; 0 reproduces the earlier targets)")
    ap.add_argument("--row-ref-from", default=None,
                    help="take the (global) TCAV-off row-distortion reference from this dataset, e.g. "
                         "E331_16035 for the single-sign E331 runs, which have no TCAV-off shots")
    ap.add_argument("--off-pool", type=int, default=2, help="TCAV-off target pooling half-width [steps]")
    args = ap.parse_args()
    orig = tr.load_dataset
    ext = None
    if args.row_ref_from:
        _, cls_r, sps_r, a_r, _ = orig(args.row_ref_from)
        ext = {None: clean_refs(a_r, cls_r, sps_r)[None]}

    def patched(name):
        ds, cls, sps, a, refs = orig(name)
        refs = {} if args.variant == "none" else (ext if ext is not None else clean_refs(a, cls, sps))
        return ds, cls, sps, a, refs

    tr.load_dataset = patched
    res = tr.build_targets(args.dataset, settle_s=args.settle_s, min_streak_frac=args.min_streak_frac,
                           off_pool_halfwidth=args.off_pool)
    res["provenance"] = np.array(json.dumps({**json.loads(str(res["provenance"])),
                                             "row_ref_from": args.row_ref_from or args.dataset}))
    if args.dataset == "E300_15673":
        out = OUT
    else:
        exp, num = args.dataset.rsplit("_", 1)
        out = OUT.parents[1] / ("stageE" if exp == "E331" else "stageD3") / num
    out.mkdir(parents=True, exist_ok=True)
    tag = (f"_settle{args.settle_s:g}" if args.settle_s else "") + \
        (f"_streak{args.min_streak_frac:g}" if args.min_streak_frac else "")
    path = out / f"targets_rowref_{args.variant}{tag}.npz"
    np.savez_compressed(path, **res)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
