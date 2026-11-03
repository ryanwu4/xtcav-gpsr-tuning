"""Stage D3 step selection redone with the camera -> Bmad sign pairing implied by the image fits (11-03):
E300 camera +90 deg = model slot 1 = Cheetah -V = Bmad -V (Stage A pinned Cheetah and Bmad TDC signs equal).
The original selection compared camera +90 with Bmad +V. Same criteria, sim sign flipped.

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageD3_step_select_bmadsign.py
-> results/stageD3/step_selection_bmadsign.json (+ figures); the D3 selection itself is untouched
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageD3_step_select as D  # noqa: E402

_orig = D.sim_curve
D.sim_curve = lambda S, sign: _orig(S, -sign)

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--tag", "_bmadsign"]
    D.main()
