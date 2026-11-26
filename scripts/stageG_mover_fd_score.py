"""Score the Bmad mover finite differences (scripts/stageG_mover_fd_make.py): every row's XTCAVF beam (all macroparticles,
drive = the heavier weight tag) through the same TCAV-off path and beam quantities as the surrogate study
(scripts/stageG_mover_jacobian.py, Probe.measure: the fitted state's segment to the IP and to DTOTR2).

  cd xtcav-gpsr-tuning && XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    PYTHONPATH=$PWD/src python scripts/stageG_mover_fd_score.py s2e_moverfd_E300_2026-11-26
-> results/stageG/mover_jacobian/bmadfd_<name>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402
from stageG_mover_jacobian import Probe  # noqa: E402


@torch.no_grad()
def main():
    name = sys.argv[1]
    camp = REPO / "data" / name
    fd = json.loads((camp / "moverfd.json").read_text())
    man = json.loads((camp / "manifest.json").read_text())
    pdir = REPO / "data" / fd["probe"]
    pt = json.loads((pdir / "probe.json").read_text())["points"]["fit"]
    m, _, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    row = pos[(fd["run"], fd["step"])]
    p = Probe(m, m.knobs().detach()[[row]].clone(), 1024)
    rows, keys = [], None
    for r in man:                                             # base row first: it sets the slice / row bin edges
        h5 = camp / f"sample_{r['idx']:05d}_XTCAVF.h5"
        if not h5.exists():
            rows.append({**{k: r[k] for k in ("idx", "delta_key", "delta_sign", "delta_um")}, "f": None})
            continue
        beam, qd, qw, _ = S.bmad_beam(m, h5)
        o = p.measure(beam, qd, qw)
        keys = keys or list(o)
        rows.append({**{k: r[k] for k in ("idx", "delta_key", "delta_sign", "delta_um")},
                     "f": [float(o[k]) for k in keys], "n_drive": int(qd.shape[1]), "n_witness": int(qw.shape[1])})
    out = REPO / "results/stageG/mover_jacobian" / f"bmadfd_{name}.json"
    out.write_text(json.dumps({**fd, "model_row": row, "keys": keys, "rows": rows}))
    print(out, sum(r["f"] is not None for r in rows), "of", len(rows), "rows")


if __name__ == "__main__":
    main()
