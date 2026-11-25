"""A single-session fit's state carried into a changed set-up at the same physical machine inputs, as an --init-state
file. The stored state holds raw values about each input's prior centre and limits, so a fit whose centre or limits
moved would start somewhere else if it loaded the old state as it is (11-24: E331's drive-fraction centre 0.75 ->
0.692 would start the input at 0.624 instead of the fitted 0.682).

  OLD     fit JSON whose best state is carried
  SETUP   fit JSON written with the new set-up (its code-path check is enough); only its settings are used

Each fitted input is set to OLD's physical value (first row; a moved centre shifts every row alike). An input whose old
value lies outside the new limits stops at the limit and is listed. Everything that is not a machine input (per-run
settings, session offsets, streak, blur, FF settings) is taken over unchanged.

  python scripts/stageG_carry_state.py results/stageE/fits/OLD.json results/stageE/fits/smoke_NEW.json --out results/stageE/fits/NEW_start.json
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


def build(d, state):
    F.configure_from_fit(d)
    _, _, models, _, _, _ = F.make_models(d["sessions"], "A", "win", "cpu")
    F.load_state(models, [state])
    m = models[0]
    keys = list(m.s.norm["knob_keys"])
    lo, hi = (torch.tensor(m.s.norm[k], dtype=torch.float64) for k in ("knob_low", "knob_high"))
    phys = lambda n: float(lo[keys.index(n)] + m.knobs()[0, keys.index(n)].double() * (hi[keys.index(n)] - lo[keys.index(n)]))
    return models, m, phys


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("setup")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-6, help="relative tolerance on a physical value")
    a = ap.parse_args()
    d_old, d_new = (json.loads((REPO / p).read_text()) for p in (a.old, a.setup))
    assert d_old["sessions"] == d_new["sessions"] and len(d_old["sessions"]) == 1, "one and the same session"
    ses = d_old["sessions"][0]
    f = copy.deepcopy(min(d_old["fits"], key=lambda q: q["final_img_loss"]))
    st = f["state"][0]
    _, m, phys = build(d_old, st)
    names = list(m.s.fit_knobs)
    want = {n: phys(n) for n in names}
    models, m, phys = build(d_new, st)
    assert list(m.s.fit_knobs) == names, "the fitted inputs differ between the two set-ups"
    moved, clamped = [], []
    for i, n in enumerate(names):
        x = want[n]
        tol = a.tol * max(1.0, abs(x))
        was = phys(n)
        if abs(was - x) < tol:
            continue
        a0, a1 = -12.0, 12.0
        for _ in range(80):                                   # the value rises with the stored raw value (tanh map)
            st["delta_raw"][i] = 0.5 * (a0 + a1)
            F.load_state(models, [st])
            a0, a1 = (st["delta_raw"][i], a1) if phys(n) < x else (a0, st["delta_raw"][i])
        (moved if abs(phys(n) - x) < tol else clamped).append((n, was, x, phys(n)))
    pn, pp = F.input_pulls(m)
    pulls = dict(zip(pn, pp.cpu().numpy().tolist()))
    f["pulls"][ses] = {k: pulls[k] for k in f["pulls"][ses]}
    out = copy.deepcopy({k: v for k, v in d_new.items() if k != "fits"})
    out.update({"tag": Path(a.out).stem, "fits": [f],
                "carried": {"from": a.old, "setup": a.setup, "moved": [q[0] for q in moved], "clamped": [q[0] for q in clamped]}})
    (REPO / a.out).write_text(json.dumps(out, indent=1))
    for lab, rows in (("carried at its value", moved), ("OUTSIDE the new limits, at the limit", clamped)):
        for n, was, x, got in rows:
            print(f"{n}: {lab}: as loaded {was:.6g}, old fit {x:.6g}, now {got:.6g} (pull {pulls[n]:+.2f})")
    print(f"{Path(a.out).name}: {len(names)} inputs, {len(moved)} re-solved, {len(clamped)} at a limit")


if __name__ == "__main__":
    main()
