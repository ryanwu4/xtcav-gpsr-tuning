"""The best new-frame surrogate beside the old incumbent (Ryan 11-16: "compare the status of the best surrogate right
now with the previous incumbent from the old no-energy-feedback dataset"). Both with the stage-1 scorer
(scripts/stageG_stage1_surrogate_score.py): sampled clouds against the Bmad clouds, both propagated MFFF -> XTCAVF
through the same final-focus stretch; per quantity the error, the skill (1 - error^2 / spread^2 of the truth over the
set) and the rank correlation with Bmad.
  old   from-scratch MFFF model (xtcav24g_mfff_scratch200_2026-11-06; old frame without the energy feedback; 37 inputs)
        held-out rows of its own table; the 237 E331 steps at the old frame's prior state (s2e_probe_E331_gs, gs_reset;
        not in its training)
  new   all data + x4 weights (with2abc_tw512; energy-feedback frame; 35 inputs)
        all held-out rows of the all-data table; the 237 E331 steps at the new frame's prior state (from its score file)
Each model is scored on its own frame's Bmad rows: the two frames are different simulations with different input
ranges, so skill and rank correlation (which normalise by the spread of each set) carry across better than the errors.

  CUDA_VISIBLE_DEVICES=0 python scripts/stageG_old_vs_new_surrogate.py
-> results/stageG/stage1/old_vs_new_surrogate.txt / .json
"""
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
from twobunch_cnf.model import load_flow

XG = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score", XG / "scripts" / "stageG_stage1_surrogate_score.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
TB = S.TB
OLD = TB / "trained/xtcav24g_mfff_scratch200_2026-11-06/checkpoints/final_ema.ckpt"
OLD_TABLE = TB / "processed/xtcav24g_mfff_bc20_P4096_2026-11-06s.h5"
PROBES = TB / "processed/probes_mfff_P4096_2026-11-09.h5"
NEW = "with2abc_tw512"
NEW_TABLE = TB / "processed/energyfb_stage1_2abc_mfff_P4096_2026-11-14.h5"
QUANT = [("spacing [um]", "bunch_spacing"), ("energy difference [MeV]", "energy_difference"), ("x offset between bunches [um]", "x_offset"),
         ("x angle offset [urad]", "xp_offset"), ("y offset between bunches [um]", "y_offset"),
         ("drive bunch length", "drive_sigma_z"), ("witness bunch length", "witness_sigma_z"), ("drive energy spread", "drive_energy_spread"),
         ("witness energy spread", "witness_energy_spread"), ("drive x size", "drive_sigma_x"), ("witness x size", "witness_sigma_x"),
         ("drive y size", "drive_sigma_y"), ("witness y size", "witness_sigma_y"), ("drive x core emittance", "drive_core_emit_x"),
         ("witness x core emittance", "witness_core_emit_x"), ("drive y core emittance", "drive_core_emit_y"), ("witness y core emittance", "witness_core_emit_y")]


def main():
    dev = "cuda"
    old = load_flow(str(OLD), map_location=dev).to(dev).eval()
    probe = json.loads((XG / "data/s2e_probe_E331_gs/probe.json").read_text())
    reset = {r["idx"]: r["run"] for r in probe["rows"] if r["point"] == "gs_reset"}
    with h5py.File(PROBES) as h:
        camp = str(h.attrs["campaigns"]).split(",").index("s2e_probe_E331_gs")
        rows = np.flatnonzero((h["campaign"][...] == camp) & np.isin(h["idx"][...], list(reset)))
    res = {"old": {"ckpt": str(OLD), "held-out": S.score(old, OLD_TABLE, "holdout", dev), "e331": S.score(old, PROBES, "all", dev, runs=reset, rows=rows)}}
    del old
    new = load_flow(str(TB / f"trained/energyfb_stage1_mfff_{NEW}_{S.D}/checkpoints/final_ema.ckpt"), map_location=dev).to(dev).eval()
    res["new"] = {"tag": NEW, "held-out": S.score(new, NEW_TABLE, "holdout", dev),
                  "e331": json.loads((XG / f"results/stageG/stage1/surrogate/{NEW}.json").read_text())["sets"]["e331"]}
    L = []
    for sname in ("held-out", "e331"):
        o, n = res["old"][sname], res["new"][sname]
        L.append(f"== {sname} rows at XTCAVF: old incumbent (n {o['n']}) | new best (n {n['n']}); each: error, skill, rank correlation" + (", rank along the L2 scans" if sname == "e331" else ""))
        for label, key in QUANT:
            def cell(s):
                e = f"{s[key]['rms']:7.1f}" if "rms" in s[key] else f"{100 * s[key]['rel_rms']:5.0f} %"
                return f"{e} {s[key]['skill']:+6.2f} {s[key]['spearman']:+5.2f}" + (f" {s[key]['scan_spearman']:+5.2f}" if "scan_spearman" in s[key] else "")
            L.append(f"   {label:32s} {cell(o)}  |  {cell(n)}")
    out = XG / "results/stageG/stage1"
    (out / "old_vs_new_surrogate.txt").write_text("\n".join(L) + "\n"); (out / "old_vs_new_surrogate.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
