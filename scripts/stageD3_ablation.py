"""Stage D3: which part of the joint window fit (J_win) buys the image match?

Starts from the unfitted model (N_full: golden injector and linac at the readback L1 / aligned L2)
and switches the J_win values on group by group, all 8 on/off combinations:

  blur    the fitted screen resolution (4 widths)
  phase   per-run L1 and L2 reference shifts and the L2 scan gain (with the three Q0-Q2FF trims and
          the vertical image scale, which J_win leaves at ~0)
  knobs   the 31 machine knobs (injector, linac energies, FF quads and sextupoles, movers)

Nothing is refitted: each combination is the J_win value or the unfitted value, scored on all
three full scans.

  PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageD3_ablation.py
-> results/stageD3/ablation.json (per-image TV of every combination)
   results/stageD3/render/ablation.npz (renders of each run's window steps and full-compression step)
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageD3_fit as R  # noqa: E402

GROUPS = {"blur": ["blur_u"],
          "phase": ["l1_shift_deg", "l2_shift_deg", "l2_gain_m1", "dtr", "log_nu_y"],
          "knobs": ["delta_raw"]}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sel = json.loads((R.OUT / "step_selection.json").read_text())
    fit = json.loads((R.OUT / "fits" / "J_win.json").read_text())
    final = min(fit["fits"], key=lambda x: x["final_img_loss"])["state"]
    runs = R.ORDER
    cfg, setup, base, ridx, scan, tgt, meta = R.build(runs, "full", False, device)
    m, _ = R.make_model(cfg, setup, base, ridx, scan, device)
    unfitted = R.state(m)                      # what N_full scores: every fit parameter at its start
    keep = [i for i, q in enumerate(meta)
            if q["step"] in sel[R.RUNS[q["run"]]["dataset"]]["kept_steps"]
            or q["step"] == sel[R.RUNS[q["run"]]["dataset"]]["i_min"]]
    out, renders = {"groups": GROUPS, "meta": meta, "combos": {}}, {}
    for on in itertools.chain.from_iterable(itertools.combinations(GROUPS, k) for k in range(4)):
        st = {k: (final[k] if any(k in GROUPS[g] for g in on) else v) for k, v in unfitted.items()}
        sc, imgs = R.score_full(st, runs, False, device)
        name = "+".join(on) or "none"
        out["combos"][name] = {"on": list(on), "per_image_tv": sc["per_image_tv"]}
        out["floors"] = sc["floors"]
        renders[name] = imgs[:, keep].astype(np.float16)
        tv = np.asarray(sc["per_image_tv"]).mean(0)
        win = {r: np.mean([tv[i] for i, q in enumerate(meta) if q["run"] == r and
                           q["step"] in sel[R.RUNS[r]["dataset"]]["kept_steps"]]) for r in runs}
        print(f"{name:18s} window TV " + " ".join(f"{r} {win[r]:.3f}" for r in runs), flush=True)
    (R.OUT / "ablation.json").write_text(json.dumps(out))
    np.savez_compressed(R.OUT / "render" / "ablation.npz", keep=np.array(keep),
                        meta=np.array(json.dumps(meta)), **renders)


if __name__ == "__main__":
    main()
