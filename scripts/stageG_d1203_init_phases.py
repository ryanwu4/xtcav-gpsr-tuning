"""The `slicebpm_runtime.py init` phases at a later window than the re-anchor's (Ryan 12-04: the re-anchor runs on the
incumbent's return trial, whose steps spread over L1 / L2; the slice-BPM scans run where the trial ends).

The window's steps go through the same targets and energy-budget configs as the re-anchor (stageG_d1203_targets.py
--one-block, stageG_d1203_eb_configs.py with 12-03's centring); the fit's model is built on them with the re-anchored
block offsets, and the model's own L1 / L2 phases per step are read as the re-anchor reads them. Prints them per step
and the median -> the init line. Nothing is fitted.

  (fit env, bash) . scripts/stageG_d1203_lib.sh; $PY scripts/stageG_d1203_init_phases.py RECORDS T0 T1 \
      [--reanchor results/stageG/d1203/tonight/reanchor_tonight.json] [--max-steps 4] [--pick last]
-> results/stageG/d1203/tonight/init_T0-T1/ (selection, configs), printed init line
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUN_KEYS = ("l1_shift_deg", "l2_shift_deg")
CENTRE = REPO / "results/stageG/d1203/machine_config_eb/B00.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("t0")
    ap.add_argument("t1")
    ap.add_argument("--reanchor", default=str(REPO / "results/stageG/d1203/tonight/reanchor_tonight.json"))
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--pick", choices=["spread", "first", "last"], default="last")
    a = ap.parse_args()
    r = json.loads(Path(a.reanchor).read_text())
    blk = next(iter(r["blocks"].values()))
    out = Path(a.reanchor).parent / f"init_{a.t0.replace(':', '')}-{a.t1.replace(':', '')}"
    rec = str(Path(a.records).resolve())
    subprocess.run([sys.executable, str(REPO / "scripts/stageG_d1203_targets.py"), "--rec", rec, "--t0", a.t0, "--t1", a.t1,
                    "--one-block", "N01", "--max-steps", str(a.max_steps), "--pick", a.pick, "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(REPO / "scripts/stageG_d1203_eb_configs.py"), "--sel", str(out / "selection.json"),
                    "--rec", rec, "--out-dir", str(out / "machine_config_eb"), "--out-sel", str(out / "selection_eb.json"),
                    "--centre-from", str(CENTRE)], check=True)
    fit = json.loads((REPO / r["fit"]).read_text())
    F.configure_from_fit(fit)
    F.D1203_SEL = str(out / "selection_eb.json")
    F.D1203["heldout"] = False
    _, _, models, _, metas, _ = F.make_models(["D1203"], "A", "win", "cuda", seed=0)
    m = models[0]
    F.load_state(models, [{k: v for k, v in s.items() if k not in RUN_KEYS} for s in fit["fits"][r["fit_index"]]["state"]])
    with torch.no_grad():
        m.l1_shift_deg.fill_(float(blk["l1_offset_deg"])), m.l2_shift_deg.fill_(float(blk["l2_offset_deg"]))
        kn = m.knobs().detach().cpu().numpy()
    keys = list(m.s.norm["knob_keys"])
    lo, hi = (np.array(m.s.norm[q], float) for q in ("knob_low", "knob_high"))
    ph = {nm: lo[keys.index(nm)] + kn[:, keys.index(nm)] * (hi - lo)[keys.index(nm)] for nm in ("L1PhaseSet", "L2PhaseSet")}
    sel = json.loads((out / "selection_eb.json").read_text())
    names = [sel[0]["steps"][q["step"]]["name"] for q in metas[0]]
    print(f"re-anchored offsets L1 {blk['l1_offset_deg']:+.2f}, L2 {blk['l2_offset_deg']:+.2f} deg "
          f"(re-anchor window median: L1 {blk['model_l1_deg']:.2f}, L2 {blk['model_l2_deg']:.2f})")
    for n, l1, l2 in zip(names, ph["L1PhaseSet"], ph["L2PhaseSet"]):
        print(f"  {n}: model L1 {l1:.2f}, L2 {l2:.2f} deg")
    l1, l2 = float(np.median(ph["L1PhaseSet"])), float(np.median(ph["L2PhaseSet"]))
    print(f"window {a.t0}-{a.t1} median -> slicebpm_runtime.py init ... --l1-deg {l1:.2f} --l2-deg {l2:.2f}")


if __name__ == "__main__":
    main()
