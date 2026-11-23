"""A single-session fit file with some machine inputs taken from another fit of the same session and set-up, for
one-at-a-time Bmad checks: which of the inputs that differ between two states the tracking responds to (11-23: the
E300 full fit against its drifted states, which the surrogate cannot tell apart and Bmad can).

Base and donor must be fits of the same session with the same priors and limits, so that the stored raw values carry
over. Checked on writing: the rebuilt model has the donor's pulls on the swapped inputs and the base's on all others.
Everything that is not a machine input (per-run settings, session offsets, streak, blur) stays the base's. The file
keeps the base's score rows (the probe scorer reads its row list from them); its image losses are the base's, not
re-evaluated.

  python scripts/stageG_swap_inputs.py results/stageE/fits/E300_H_long_e331conv.json \\
      results/stageE/fits/E300_H_long_e331conv_sub05f_from_fit.json --tag l0af --inputs L0AF_phase_offset_deg
-> results/stageE/fits/<base tag>_swap_<tag>.json      (FF settings as ff:<name>; --inputs all: every machine input)
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("donor")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    a = ap.parse_args()
    d, dd = (json.loads((REPO / p).read_text()) for p in (a.base, a.donor))
    assert d["sessions"] == dd["sessions"] and len(d["sessions"]) == 1, "base and donor: one and the same session"
    ses = d["sessions"][0]
    b, bd = (min(q["fits"], key=lambda q: q["final_img_loss"]) for q in (d, dd))
    names, ff = list(b["pulls"][ses]), list(b.get("ff", {}).get(ses, {}))
    assert names == list(bd["pulls"][ses]) and ff == list(bd.get("ff", {}).get(ses, {})), "base and donor inputs differ"
    if a.inputs == ["all"]:
        a.inputs = names + [f"ff:{k}" for k in ff]
    f = copy.deepcopy(b)
    st, sd = f["state"][0], bd["state"][0]
    for n in a.inputs:
        if n.startswith("ff:"):
            st["ff_pull"][ff.index(n[3:])] = sd["ff_pull"][ff.index(n[3:])]
            f["ff"][ses][n[3:]] = copy.deepcopy(bd["ff"][ses][n[3:]])
        else:
            st["delta_raw"][names.index(n)] = sd["delta_raw"][names.index(n)]
            f["pulls"][ses][n] = bd["pulls"][ses][n]
    tag = f"{d['tag']}_swap_{a.tag}"
    out = copy.deepcopy({k: v for k, v in d.items() if k != "fits"})
    out.update({"tag": tag, "fits": [f], "swapped": {"base": a.base, "donor": a.donor, "inputs": a.inputs}})
    F.configure_from_fit(out)
    _, _, models, _, _, _ = F.make_models([ses], "A", "win", "cpu")
    F.load_state(models, [st])
    got = dict(zip(*(lambda n, p: (n, p.cpu().numpy().tolist()))(*F.input_pulls(models[0]))))
    want = dict(f["pulls"][ses])
    want.update({f"ff:{k}": v["pull"] for k, v in f.get("ff", {}).get(ses, {}).items()})
    err = max(abs(got[k] - want[k]) for k in want)
    assert err < 1e-6, f"pulls not reproduced (max error {err:.2e})"
    dst = REPO / "results/stageE/fits" / f"{tag}.json"
    dst.write_text(json.dumps(out, indent=1))
    was = {n: (b["ff"][ses][n[3:]]["pull"] if n.startswith("ff:") else b["pulls"][ses][n]) for n in a.inputs}
    moved = [n for n in a.inputs if abs(want[n] - was[n]) >= 0.005]
    print(f"{dst.name}: " + ", ".join(f"{n} {was[n]:+.2f} -> {want[n]:+.2f}" for n in moved) + f" (pulls reproduced, max error {err:.1e})")


if __name__ == "__main__":
    main()
