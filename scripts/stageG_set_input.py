"""A single-session fit file with some machine inputs set to given physical values, for Bmad checks at a state that is
not a fit (as stageG_swap_inputs.py, which takes the values from another fit). Everything else stays the base fit's;
the file keeps the base's score rows, its image losses are the base's, not re-evaluated.

  --value NAME X      the input at the physical value X (must lie inside its limits)
  --drive-share S     the drive-fraction input such that the simulation's drive charge share is S at the fit's pulse
                      lengths: share = f sd / (f sd + (1 - f) sw), f the input (height of the drive laser pulse), sd / sw
                      the drive / witness pulse lengths (register item 1; the fit's model has the share f itself)

  python scripts/stageG_set_input.py results/stageE/fits/E300_H_long_e331conv.json --tag share072 --drive-share 0.7203
-> results/stageE/fits/<base tag>_set_<tag>.json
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
DF, SD, SW = "drive_fraction", "distgen:t_dist:dists:d2:sigma_t:value", "distgen:t_dist:dists:d1:sigma_t:value"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--value", nargs=2, action="append", default=[], metavar=("NAME", "X"))
    ap.add_argument("--drive-share", type=float, default=None)
    a = ap.parse_args()
    d = json.loads((REPO / a.base).read_text())
    assert len(d["sessions"]) == 1, "one session"
    ses = d["sessions"][0]
    f = copy.deepcopy(min(d["fits"], key=lambda q: q["final_img_loss"]))
    st = f["state"][0]
    tag = f"{d['tag']}_set_{a.tag}"
    out = copy.deepcopy({k: v for k, v in d.items() if k != "fits"})
    out.update({"tag": tag, "fits": [f]})
    F.configure_from_fit(out)
    _, _, models, _, _, _ = F.make_models([ses], "A", "win", "cpu")
    m = models[0]
    F.load_state(models, [st])
    keys, names = list(m.s.norm["knob_keys"]), list(m.s.fit_knobs)
    lo, hi = (torch.tensor(m.s.norm[k], dtype=torch.float64) for k in ("knob_low", "knob_high"))

    def phys(name):
        j = keys.index(name)
        return float(lo[j] + m.knobs()[0, j].double() * (hi[j] - lo[j]))

    before = {n: phys(n) for n in (DF, SD, SW)}
    share = lambda v: v[DF] * v[SD] / (v[DF] * v[SD] + (1.0 - v[DF]) * v[SW])
    sets = [(n, float(x)) for n, x in a.value]
    if a.drive_share is not None:
        s, sd, sw = a.drive_share, before[SD], before[SW]
        sets.append((DF, s * sw / (s * sw + (1.0 - s) * sd)))
    for n, x in sets:
        i, a0, a1 = names.index(n), -12.0, 12.0
        for _ in range(80):                                   # the value rises with the stored raw value (tanh map)
            st["delta_raw"][i] = 0.5 * (a0 + a1)
            F.load_state(models, [st])
            a0, a1 = (st["delta_raw"][i], a1) if phys(n) < x else (a0, st["delta_raw"][i])
        assert abs(phys(n) - x) < 1e-6 * max(1.0, abs(x)), f"{n}: {x} not reached ({phys(n)}); outside its limits?"
    pn, pp = F.input_pulls(m)
    pulls = dict(zip(pn, pp.cpu().numpy().tolist()))
    was = dict(f["pulls"][ses])
    for n, _ in sets:
        f["pulls"][ses][n] = pulls[n]
    err = max(abs(pulls[k] - v) for k, v in f["pulls"][ses].items())
    assert err < 1e-6, f"pulls not reproduced (max error {err:.2e})"
    after = {n: phys(n) for n in (DF, SD, SW)}
    out["set"] = {"base": a.base, "values": dict(sets), "drive_share_simulation": {"before": share(before), "after": share(after)}}
    dst = REPO / "results/stageE/fits" / f"{tag}.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{dst.name}: " + ", ".join(f"{n} {x:.5g} (pull {was[n]:+.2f} -> {pulls[n]:+.2f})" for n, x in sets)
          + f"; simulation's drive share {share(before):.4f} -> {share(after):.4f}; pulse lengths drive {after[SD]:.3f}, witness {after[SW]:.3f} ps")


if __name__ == "__main__":
    main()
