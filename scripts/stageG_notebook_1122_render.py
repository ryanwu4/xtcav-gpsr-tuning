"""Renders for the notebook figures of 2026-11-22 (entry "After the energy correction ..."), GPU.

Each fit's own E331 model is rebuilt as the Bmad-probe scorer does (stageF_score_bmad_probe.build), and for the rows
asked for the measured target, the surrogate's image and the Bmad image of the same state (the probe's tracked XTCAVF
beam through the same screen model, stageF_score_bmad_probe.render) are cached. Nothing is fitted.

  main   the reduced fit in the standing set-up: all fitted steps (images), and at a few steps the particle clouds of
         surrogate and Bmad at the XTCAV entrance (cheetah coordinates x, px, y, py, tau, delta; drive first)
  seq    the probed fits of the entry's fit table, images at three steps (one run per laser delay setting)
  ka     the four known-answer fits: truth image (the fit target), surrogate image and Bmad image of the recovered state

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 \\
    PYTHONPATH=$PWD/src python scripts/stageG_notebook_1122_render.py [--stages main,seq,ka]
-> results/stageG/notebook_1122/{main,seq,ka}.npz + .json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
import stageF_score_bmad_probe as S  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "notebook_1122"
MAIN = "s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit"
SEQ = {"prior": "s2e_efb_probe_E331_newprior", "l1m3": "s2e_efb_probe_E331_corr0", "l1readback": "s2e_efb_probe_E331_under",
       "limited": "s2e_efb_probe_E331_limits", "standing_full": "s2e_efb_probe_E331_limits_psdl1_gain088",
       "standing_reduced": MAIN}
KA = {"t1_full": "s2e_efb_probe_E331_R_reduced1119", "t1_reduced": "s2e_efb_probe_E331_R_reduced1119_sub05f_from_fit",
      "t2_full": "s2e_efb_probe_E331_R_full1119", "t2_reduced": "s2e_efb_probe_E331_R_full1119_sub05f_from_fit"}
SHOW = [("16032", 23), ("16023", 39), ("16033", 46)]          # the steps of the 11-19 progression slide
CLOUDS = [("16023", 39), ("16023", 46), ("16032", 23), ("16033", 46)]


def open_probe(name):
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    tag = "fit" if "fit" in probe["points"] else next(iter(probe["points"]))
    pt = probe["points"][tag]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    idx = {(r["run"], r["step"]): r["idx"] for r in probe["rows"] if r["point"] == tag}
    return pdir, pt, m, t, pos, idx


@torch.no_grad()
def images(m, t, i, h5):
    s = 0 if float(t["images"][0, i].sum()) > 0 else 1
    out = {"real": t["images"][s, i], "cnf": m.forward_full(rows=[i])[0][s, 0]}
    if h5 is not None and h5.exists():
        beam, qd, qw, _ = S.bmad_beam(m, h5)
        out["bmad"] = S.render(m, beam, qd, qw, i)[0][s, 0]
    return s, {k: v.float().cpu().numpy() for k, v in out.items()}


def model_info(m, pt):
    return {"fit": str(pt["fit"]), "state": pt["state"], "pixel_m": float(m.s.grid.pixel_m), "cal_scaled": float(F.E331_CAL_SCALED),
            "veff_frac": float(m.veff_fraction()), "E_ref": float(m.E_ref), "n": int(m.n),
            "energy_scale": float(torch.exp(m.log_nu_y)), "blur_px": m.blur_sigma_px().tolist() if m.fit_blur else None}


def stage_main():
    pdir, pt, m, t, pos, idx = open_probe(MAIN)
    keys = sorted(idx, key=lambda k: idx[k])
    cache = {k: [] for k in ("real", "cnf", "bmad")}
    rows = []
    for n, (run, step) in enumerate(keys):
        i = pos[(run, step)]
        s, im = images(m, t, i, pdir / f"sample_{idx[(run, step)]:05d}_XTCAVF.h5")
        if "bmad" not in im:
            continue
        for k in cache:
            cache[k].append(im[k])
        rows.append({"run": run, "step": int(step), "slot": int(s), "row": int(i),
                     "tv_cnf": float(np.abs(im["cnf"] - im["real"]).sum()), "tv_bmad": float(np.abs(im["bmad"] - im["real"]).sum()),
                     "tv_cnf_bmad": float(np.abs(im["cnf"] - im["bmad"]).sum())})
        if n % 40 == 0:
            print("main", n, len(keys), rows[-1], flush=True)
    out = {k: np.stack(v).astype(np.float32) for k, v in cache.items()}
    for run, step in CLOUDS:
        i = pos[(run, step)]
        with torch.no_grad():
            beam, qd, qw = m._beam(m.knobs()[[i]], [i])
            bb, bqd, bqw, _ = S.bmad_beam(m, pdir / f"sample_{idx[(run, step)]:05d}_XTCAVF.h5")
        tag = f"{run}_{step}"
        out[f"cloud_cnf_{tag}"] = beam.particles[0, :, :6].float().cpu().numpy()
        out[f"q_cnf_{tag}"] = torch.cat([qd, qw], dim=1)[0].float().cpu().numpy()
        out[f"cloud_bmad_{tag}"] = bb.particles[0, :, :6].float().cpu().numpy()
        out[f"q_bmad_{tag}"] = torch.cat([bqd, bqw], dim=1)[0].float().cpu().numpy()
        out[f"nd_{tag}"] = np.array([m.n, bqd.shape[1]])
        print("cloud", tag, out[f"cloud_cnf_{tag}"].shape, out[f"cloud_bmad_{tag}"].shape, flush=True)
    np.savez_compressed(OUT / "main.npz", **out)
    scan = {(q["run"], q["step"]): q["scan_deg"] for q in json.loads((pdir / "probe.json").read_text())["rows"]}
    for r in rows:
        r["scan_deg"] = float(scan[(r["run"], r["step"])])
    (OUT / "main.json").write_text(json.dumps({"probe": MAIN, "model": model_info(m, pt), "rows": rows, "clouds": CLOUDS}, indent=1))
    del m
    torch.cuda.empty_cache()


def stage_few(name, probes):
    out, info = {}, {}
    for tag, probe in probes.items():
        pdir, pt, m, t, pos, idx = open_probe(probe)
        info[tag] = {"probe": probe, "model": model_info(m, pt), "tv": {}}
        for run, step in SHOW:
            if (run, step) not in idx or (run, step) not in pos:
                print(tag, "missing", run, step, flush=True)
                continue
            s, im = images(m, t, pos[(run, step)], pdir / f"sample_{idx[(run, step)]:05d}_XTCAVF.h5")
            for k, v in im.items():
                out[f"{tag}_{k}_{run}_{step}"] = v.astype(np.float32)
            info[tag]["tv"][f"{run}_{step}"] = {k: float(np.abs(im[k] - im["real"]).sum()) for k in im if k != "real"}
        print(name, tag, info[tag]["tv"], flush=True)
        del m
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / f"{name}.npz", **out)
    (OUT / f"{name}.json").write_text(json.dumps({"show": SHOW, "points": info}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="main,seq,ka")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for st in a.stages.split(","):
        if st == "main":
            stage_main()
        elif st == "seq":
            stage_few("seq", SEQ)
        elif st == "ka":
            stage_few("ka", KA)
        print("done", st, flush=True)


if __name__ == "__main__":
    main()
