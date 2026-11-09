"""Stage G identifiability study (Ryan 11-08): known-answer E331 targets from a Bmad probe.

For one probe point (fit JSON + state, stageF_make_bmad_probe.py), every finished row's Bmad XTCAVF beam goes through
the point's own image chain (stageF_score_bmad_probe.render: back-drift, TCAV at the point's streak, screen optics,
beam-frame render, row correction, blur, anchoring) and becomes the target of its (run, step), in the slot the real
target uses. The per-run files keep the real targets' layout and noise weights (floors) and are written in the camera
frame (the E331 orientation flips rows, run_stageE_fit.HYP), so run_stageE_fit --e331-targets <dir> reads them like
the real ones. Steps without a Bmad row (outside the fitted windows) get no target; the TCAV-off run 16035 is not in
the probes and is left out. truth.json records the true input pulls and per-run settings for stageG_recovery_score.py.

  PYTHONPATH=$PWD/src python scripts/stageG_truth_targets.py s2e_probe_E331_gb gb --out results/stageG/truth/gb [--device cpu]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from stageF_score_bmad_probe import bmad_beam, build, render  # noqa: E402
from xtcav_gpsr_tuning.screen import image_zlobe_split  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("point")
    ap.add_argument("--out", required=True, help="repo-relative directory for <run>.npz + truth.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"][a.point]
    m, t, pos, _ = build(pt["fit"], pt["state"], a.device)
    assert F.HYP["E331"] == (True, False), "camera frame = model frame with rows flipped"
    runs = {r["run"]: r for r in F.SESSIONS["E331"]() if not r["off_only"]}
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    new = {run: {} for run in runs}
    missing = 0
    for q in (q for q in probe["rows"] if q["point"] == a.point):
        h5, js = pdir / f"sample_{q['idx']:05d}_XTCAVF.h5", pdir / f"sample_{q['idx']:05d}.json"
        if not (js.exists() and json.loads(js.read_text()).get("success", False) and h5.exists()):
            missing += 1
            continue
        i = pos[(q["run"], q["step"])]
        s = 0 if float(t["images"][0, i].sum()) > 0 else 1              # the real target's slot (model frame)
        beam, qd, qw, _ = bmad_beam(m, h5)
        img, _, _ = render(m, beam, qd, qw, i)
        im = img[s, 0]
        new[q["run"]][q["step"]] = (s, im.flip(-2).cpu().numpy(), float(image_zlobe_split(im[None])[0]))
    n_tot = 0
    for run, r in runs.items():
        assert F.E331_TARGETS_DIR is None, "the truth point must be a real-data fit"
        real = np.load(REPO / F._e331_targets(run)[0])
        d = {k: real[k] for k in real.files}
        imgs = np.zeros_like(d["images"])
        splits = np.full_like(d["splits"], np.nan)
        floors = np.full_like(d["floors_tv"], np.nan)
        for step, (s, im, sp) in new[run].items():
            imgs[step, s] = im
            splits[step, s] = sp
            floors[step, s] = d["floors_tv"][step, s]
        d.update(images=imgs, splits=splits, floors_tv=floors,
                 provenance=json.dumps({"truth_probe": a.probe, "point": a.point, "fit": pt["fit"], "state": pt["state"],
                                        "real_targets_layout": str(json.loads(str(real["provenance"])).get("dataset"))}))
        np.savez(out / f"{run}.npz", **d)
        n_tot += len(new[run])
    names, p = F.input_pulls(m)
    per_run = F.summary([m], [F.SESSIONS["E331"]()], [[{"session": "E331"}]])
    truth = {"probe": a.probe, "point": a.point, "fit": pt["fit"], "state": pt["state"],
             "pulls": dict(zip(names, map(float, p.detach().cpu()))), "per_run": per_run["per_run"],
             "veff_frac": float(m.veff_fraction()), "n_targets": n_tot, "missing_rows": missing}
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"{out}: {n_tot} targets in {len(runs)} runs ({missing} probe rows missing); streak {truth['veff_frac']:+.3f}")


if __name__ == "__main__":
    main()
