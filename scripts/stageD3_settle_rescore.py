"""Stage D3: score fitted states on the drop-during-settle targets (targets_rowref_clean_<tag>.npz).

For each arm, scores its best state on the current and on the tagged targets (full scans), and
reports each run's window error and the target-to-target change at the window steps.

  PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageD3_settle_rescore.py settle1 N_full J_win
-> results/stageD3/settle_rescore_<tag>.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageD3_fit as R  # noqa: E402


def window_tv(sc, win):
    tv = np.asarray(sc["per_image_tv"]).mean(0)
    return {r: float(np.mean([tv[i] for i, q in enumerate(sc["meta"]) if q["run"] == r and q["step"] in win[r]]))
            for r in R.ORDER}


def main():
    tag, arms = sys.argv[1], sys.argv[2:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    win = R.windows()
    old_paths = {r: R.RUNS[r]["targets"] for r in R.ORDER}
    new_paths = {r: p.replace(".npz", f"_{tag}.npz") for r, p in old_paths.items()}
    out = {"tag": tag, "target_change": {}, "arms": {}}
    for r in R.ORDER:
        a, b = (np.load(R.REPO / p[r])["images"] for p in (old_paths, new_paths))
        st = win[r]
        d = np.abs(a[st] - b[st]).sum(axis=(-2, -1))           # (step, sign) TV between target versions
        out["target_change"][r] = {"median": float(np.median(d)), "max": float(d.max())}
        print(f"{r}: window targets change by TV median {np.median(d):.3f}, max {d.max():.3f}", flush=True)
    for arm in arms:
        f = json.loads((R.OUT / "fits" / f"{arm}.json").read_text())
        st = (f["score_full"] if arm == "N_full" else min(f["fits"], key=lambda x: x["final_img_loss"]))
        state = None if arm == "N_full" else st["state"]
        res = {}
        for which, paths in (("current", old_paths), (tag, new_paths)):
            for r in R.ORDER:
                R.RUNS[r]["targets"] = paths[r]
            if state is None:
                cfg, setup, base, ridx, scan, tgt, meta = R.build(R.ORDER, "full", False, device)
                m, _ = R.make_model(cfg, setup, base, ridx, scan, device)
                state = R.state(m)
            sc, _ = R.score_full(state, R.ORDER, False, device)
            res[which] = window_tv(sc, win)
        out["arms"][arm] = res
        print(f"{arm}: window TV current " + " ".join(f"{res['current'][r]:.3f}" for r in R.ORDER)
              + f" | {tag} " + " ".join(f"{res[tag][r]:.3f}" for r in R.ORDER) + f"  ({' / '.join(R.ORDER)})",
              flush=True)
    for r in R.ORDER:
        R.RUNS[r]["targets"] = old_paths[r]
    (R.OUT / f"settle_rescore_{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
