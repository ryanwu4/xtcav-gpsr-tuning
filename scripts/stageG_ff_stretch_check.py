"""Is the final-focus stretch (MFFF -> XTCAVF: Q5FF / Q4FF / Q3FF and four correctors) where Bmad and the fit's model
part? The fit tracks that stretch in Cheetah (ForwardModel._beam, xtcav_segment.mfff.ff_segment) with the fitted
settings; a Bmad probe tracks it in Bmad and the scorer (stageF_score_bmad_probe.py) takes Bmad's beam at XTCAVF. Each
probe row also has Bmad's beam at MFFF. Per row, three images through the same screen path, calibration and blur:

  bmad      Bmad's XTCAVF beam (the scorer's "Bmad" image)
  bmad_ff   Bmad's MFFF beam through the fit's Cheetah stretch at the fitted settings
  surr      the surrogate's beam (through the same Cheetah stretch)

  bmad_ff against bmad   the stretch alone: Cheetah against Bmad from the same beam
  surr against bmad_ff   the surrogate's beam against Bmad's at MFFF, the stretch being the same for both
  bmad_ff against the measured image: what Bmad would score if the stretch acted as it does in the fit

Since Cheetah reproduces Bmad's stretch (11-23: image distance below 1e-5 from the same MFFF beam), two exchanges
need no new tracking:
  --ff-from FIT.json [--ff-keys Q4FFkG ...]   the stretch at another fit's settings (all seven, or the ones named), on
                                              this probe's MFFF beams: what Bmad would give with only those settings changed
  --beams PROBE                               this probe's fit (stretch settings, calibration, blur) with another probe's
                                              Bmad beams, matched by run and step: the machine inputs ahead of MFFF exchanged

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageG_ff_stretch_check.py s2e_efb_probe_E300_e331conv [--every 2] [--tag T]
-> results/stageG/ff_stretch/<probe>[_<point>][_<tag>].json and one line of medians per point
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageF_score_bmad_probe import bmad_beam, build, render, sep_cal  # noqa: E402
from xtcav_gpsr_tuning.convert import cloud_to_beam  # noqa: E402
from xtcav_gpsr_tuning.s2e_probe import load_s2e_cloud  # noqa: E402
from xtcav_gpsr_tuning.segment import back_drift  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def mfff_beam(m, h5):
    """Bmad's MFFF beam through the model's own stretch, as ForwardModel._beam does for the surrogate's cloud."""
    import cheetah
    from xtcav_segment.mfff import ff_segment
    cloud, w, nd = load_s2e_cloud(h5)
    dev = m.base.device
    c = torch.as_tensor(cloud, dtype=torch.float64, device=dev).unsqueeze(0)
    q = torch.as_tensor(w, dtype=torch.float64, device=dev).unsqueeze(0)
    beam = ff_segment(m.ff_spec, dict(zip(m.ff_keys, m.ff_values())), +1, device=dev).track(cloud_to_beam(c, m.E_ref, q, device=dev))
    p, qc = beam.particles, beam.particle_charges
    tau = p[..., 4] - (p[..., 4] * qc).sum(-1, keepdim=True) / qc.sum(-1, keepdim=True)
    p = torch.cat([p[..., :4], tau.unsqueeze(-1), p[..., 5:]], dim=-1)
    beam = cheetah.ParticleBeam(particles=p, energy=beam.energy, particle_charges=qc,
                                survival_probabilities=beam.survival_probabilities, s=beam.s, species=beam.species)
    return back_drift(beam, m.handoff_back_drift_m), q[:, :nd], q[:, nd:]


def dist(a, b):
    return float(np.mean([float((x - y).abs().sum()) for x, y in zip(a, b)]))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--every", type=int, default=1, help="every n-th row of each point")
    ap.add_argument("--ff-from", default=None, help="fit JSON whose stretch settings replace this probe's fit's")
    ap.add_argument("--ff-keys", nargs="+", default=None, help="with --ff-from: only these settings")
    ap.add_argument("--beams", default=None, help="probe whose Bmad beams are used (point fit), matched by run and step")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    bdir, bidx = pdir, None
    if a.beams:
        bdir = REPO / "data" / a.beams
        bidx = {(q["run"], q["step"]): q["idx"] for q in json.loads((bdir / "probe.json").read_text())["rows"] if q["point"] == "fit"}
    out = REPO / "results/stageG/ff_stretch"
    out.mkdir(parents=True, exist_ok=True)
    for tag, pt in probe["points"].items():
        m, t, pos, _ = build(pt["fit"], pt["state"], a.device)
        if a.ff_from:
            d = json.loads((REPO / a.ff_from).read_text())
            ff = min(d["fits"], key=lambda q: q["final_img_loss"])["ff"][m.session]
            for j, k in enumerate(m.ff_keys):
                if a.ff_keys is None or k in a.ff_keys:
                    m.ff_base[j] += float(ff[k]["value"]) - float(m.ff_values()[j])
        recs = []
        for r in [q for q in probe["rows"] if q["point"] == tag][::a.every]:
            idx = r["idx"] if bidx is None else bidx.get((r["run"], r["step"]))
            if idx is None:
                continue
            x, f, js = (bdir / f"sample_{idx:05d}{s}" for s in ("_XTCAVF.h5", "_MFFF.h5", ".json"))
            if not (js.exists() and json.loads(js.read_text()).get("success", False) and x.exists() and f.exists()):
                continue
            i = pos[(r["run"], r["step"])]
            slots = [s for s in (0, 1) if float(t["images"][s, i].sum()) > 0]
            real = [t["images"][s, i] for s in slots]
            ci = m.forward_full(rows=[i], sep_cal_scaled=sep_cal(m))[0]          # also sets the screen quads, as in the scorer
            beam, qd, qw, _ = bmad_beam(m, x)
            bi = render(m, beam, qd, qw, i)[0]
            fi = render(m, *mfff_beam(m, f), i)[0]
            c, b, ff = ([im[s, 0] for s in slots] for im in (ci, bi, fi))
            recs.append({"run": r["run"], "step": r["step"], "bmad_meas": dist(b, real), "bmadff_meas": dist(ff, real), "surr_meas": dist(c, real),
                         "bmadff_bmad": dist(ff, b), "surr_bmadff": dist(c, ff), "surr_bmad": dist(c, b)})
        ff_vals = dict(zip(m.ff_keys, (float(v) for v in m.ff_values())))
        med = {k: float(np.median([q[k] for q in recs])) for k in recs[0] if k not in ("run", "step")}
        name = a.probe + ("" if tag == "fit" else f"_{tag}") + (f"_{a.tag}" if a.tag else "")
        (out / f"{name}.json").write_text(json.dumps({"probe": a.probe, "point": tag, "fit": pt["fit"], "ff_from": a.ff_from, "ff_keys": a.ff_keys,
                                                      "beams": a.beams, "ff_values": ff_vals, "median": med, "rows": recs}, indent=1))
        print(f"{name[-44:]:44s} {len(recs):3d} rows  Bmad-meas {med['bmad_meas']:.3f}  Bmad(MFFF)+Cheetah stretch-meas {med['bmadff_meas']:.3f}  "
              f"surr-meas {med['surr_meas']:.3f} | stretch alone {med['bmadff_bmad']:.3f}  surr against Bmad at MFFF {med['surr_bmadff']:.3f}  "
              f"surr-Bmad {med['surr_bmad']:.3f} | Q3FF {ff_vals['Q3FFkG']:+.2f} Q4FF {ff_vals['Q4FFkG']:+.2f} Q5FF {ff_vals['Q5FFkG']:+.2f} kG", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
