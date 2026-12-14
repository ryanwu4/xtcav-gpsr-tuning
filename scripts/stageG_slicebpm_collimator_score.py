"""Score the Bmad collimator check (stageG_slicebpm_collimator.py): what the slice BPM would read at BPMs 3156 / 3218,
three ways, through the shared Cheetah path (XTCAVF beams, the state's fitted FF trims, TCAV off):
  energy bins     the full beam binned in delta at the BPM, NSLICE equal-charge bins (what the surrogate does)
  selected        the full beam's particles grouped by their x window at CN2069 (same particles as the slit, but
                  tracked with the whole beam's CSR)
  collimated      the slit's own re-track (only those particles cross the rest of BC20)
and the bunch reading: drive-only minus witness-only re-tracks against the full beam's drive - witness offset.
For each, the base row's values and the response to every mover axis ((+h) - (-h)) / 2h per 100 um, with the
surrogate's response (results/stageG/slicebpm/model_<tag>.json, energy bins) beside it.

  XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src:$PWD/scripts \\
    python scripts/stageG_slicebpm_collimator_score.py [--model-tag v1]
-> results/stageG/slicebpm/collimator_score.json, and a printed report
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import stageF_score_bmad_probe as S
from stageG_slicebpm_model import BPMS, NSLICE, STATES, BPMProbe, wquantile_edges

REPO = Path(__file__).resolve().parents[1]
CAMPAIGNS = {"E331_16021_37": "s2e_slicebpm_E331_2026-12-03", "E300_15668_6": "s2e_slicebpm_E300_2026-12-03"}
AXES = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset",
        "S1ER_xOffset", "S1ER_yOffset"]


@torch.no_grad()
def at_bpms(p, h5):
    """Particles (x, y, delta) and charges at each BPM, drive first; n_drive. As S.bmad_beam, without its spacing
    (a slit or bunch re-track may hold one bunch only)."""
    m = p.m
    cloud, w, nd = S.load_s2e_cloud(h5)
    dev = m.base.device
    qt = torch.as_tensor(w, dtype=torch.float64, device=dev).unsqueeze(0)
    beam = S.back_drift(S.cloud_to_beam(torch.as_tensor(cloud, dtype=torch.float64, device=dev).unsqueeze(0), m.E_ref,
                                        qt, device=dev), m.handoff_back_drift_m)
    for i, (quad, k1b) in enumerate(zip(m._quads, m._k1_base)):
        quad.k1 = k1b * (1.0 + m.dtr[i])
    m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=p.k0.device)
    out = {b: seg.track(beam).particles[0][:, [0, 2, 5]].cpu().numpy() for b, seg in p.segs.items()}
    return out, w, nd


def wavg(v, w):
    return float((v * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def readings(p, sdir, edges):
    """All readings of one row (one mover setting), um."""
    r = {}
    full, q, nd = at_bpms(p, sdir / "full_XTCAVF.h5")
    xcn, isd = np.load(sdir / "cn2069_x.npy")
    order = np.concatenate([np.where(isd > 0.5)[0], np.where(isd < 0.5)[0]])    # drive first, as load_s2e_cloud
    xcn = xcn[order]
    log = json.loads((sdir / "windows.json").read_text())
    matched = len(xcn) == len(q)                       # a loss after CN2069 breaks the particle order: no "selected"
    win = log["windows_m"]
    for b, a in full.items():
        for k, name in ((0, "x"), (1, "y")):
            dr, wi = wavg(a[:nd, k], q[:nd]), wavg(a[nd:, k], q[nd:])
            r[f"{b}_align_{name}|full"] = (dr - wi) * 1e6
            bins = np.digitize(a[:, 2], edges[1:-1])
            for s in range(NSLICE):
                r[f"{b}_slice_{name}[{s}]|energy"] = wavg(a[bins == s, k], q[bins == s]) * 1e6
                lo, hi = win[f"slice_{s}"]
                sel = (xcn > lo) & (xcn < hi) if matched else None
                r[f"{b}_slice_{name}[{s}]|selected"] = wavg(a[sel, k], q[sel]) * 1e6 if matched else float("nan")
    for s in range(NSLICE):
        c, qc, _ = at_bpms(p, sdir / f"slice_{s}_XTCAVF.h5")
        for b, a in c.items():
            for k, name in ((0, "x"), (1, "y")):
                r[f"{b}_slice_{name}[{s}]|collimated"] = wavg(a[:, k], qc) * 1e6
    one = {}
    for bunch in ("drive", "witness"):
        c, qc, _ = at_bpms(p, sdir / f"{bunch}_XTCAVF.h5")
        one[bunch] = {(b, k): wavg(a[:, k], qc) for b, a in c.items() for k in (0, 1)}
    for b in BPMS:
        for k, name in ((0, "x"), (1, "y")):
            r[f"{b}_align_{name}|bunchbpm"] = (one["drive"][(b, k)] - one["witness"][(b, k)]) * 1e6
    return r, {k: v["charge_nC"] for k, v in log["re_tracks"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", default="v1")
    a = ap.parse_args()
    model = {s["state"]: s for s in json.loads((REPO / f"results/stageG/slicebpm/model_{a.model_tag}.json").read_text())["states"]}
    report = {}
    for state, camp in CAMPAIGNS.items():
        probe, run, step, *point = STATES[state]
        pt = json.loads((REPO / "data" / probe / "probe.json").read_text())["points"][point[0] if point else "fit"]
        m, _, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
        p = BPMProbe(m, m.knobs().detach()[[pos[(run, step)]]].clone(), 1024)
        cdir = REPO / "data" / camp
        rows = json.loads((cdir / "manifest.json").read_text())
        h = float(json.loads((cdir / "slicebpm.json").read_text())["h_um"])
        base, q0, _ = at_bpms(p, cdir / "slices/00000/full_XTCAVF.h5")    # delta does not change between the BPMs
        edges = wquantile_edges(torch.as_tensor(base["bpm3156"][:, 2]), torch.as_tensor(q0), NSLICE).numpy()
        R, charges = {}, {}
        for r in rows:
            R[r["jacobian_delta"]], charges[r["jacobian_delta"]] = readings(p, cdir / "slices" / f"{r['idx']:05d}", edges)
        keys = list(R["centre"])
        resp = {}
        for ax in AXES:
            plus, minus = R.get(f"{ax}+{h:g}um"), R.get(f"{ax}-{h:g}um")
            if plus and minus:
                resp[ax] = {k: (plus[k] - minus[k]) / (2 * h) * 100 for k in keys}   # um per 100 um
        mod = model[state]
        mJ = {ax: dict(zip(mod["keys"], np.array(mod["J_central_per_um"][f"{ax}|200"]) * 100)) for ax in AXES}
        report[state] = {"base": R["centre"], "response_per_100um": resp, "charges_nC": charges["centre"],
                         "model_response_per_100um": mJ}
        print(f"\n===== {state} ({camp}); slit charges nC: "
              + ", ".join(f"{k} {v:.3f}" for k, v in charges["centre"].items()))
        for b in BPMS:
            for name in ("x", "y"):
                sl = lambda ver, src: np.array([src[f"{b}_slice_{name}[{s}]|{ver}"] for s in range(NSLICE)])
                e, s_, c = (sl(v, R["centre"]) for v in ("energy", "selected", "collimated"))
                shape = lambda v: v - np.nanmean(v)
                print(f"{b} {name}: base slices (um)  energy {np.round(e).astype(int).tolist()}\n"
                      f"{'':13s}selected {np.round(s_).astype(int).tolist()}\n{'':13s}collimated {np.round(c).astype(int).tolist()}"
                      f"\n{'':13s}rms collimated-selected {np.sqrt(np.nanmean((c - s_) ** 2)):.1f}, shape only "
                      f"{np.sqrt(np.nanmean((shape(c) - shape(s_)) ** 2)):.1f}; selected-energy shape "
                      f"{np.sqrt(np.nanmean((shape(s_) - shape(e)) ** 2)):.1f}")
                print(f"{'':13s}align full {R['centre'][f'{b}_align_{name}|full']:.1f}, "
                      f"bunch BPM {R['centre'][f'{b}_align_{name}|bunchbpm']:.1f}")
        print("response per 100 um: |collimated|/|selected|, cos; |collimated|/|energy|, cos; "
              "cosine(energy, model), |energy| / |model| (slices at both BPMs, in-plane)")
        for ax, rr in resp.items():
            pl = ax.split("_")[1][0]                   # "S1EL_xOffset" -> "x"
            v = lambda ver: np.array([rr[f"{b}_slice_{pl}[{s}]|{ver}"] for b in BPMS for s in range(NSLICE)])
            mv = np.array([mJ[ax][f"{b}_slice_{pl}[{s}]"] for b in BPMS for s in range(NSLICE)])
            c, s_, e = v("collimated"), v("selected"), v("energy")
            cos = lambda u, w: float(np.nansum(u * w) / np.sqrt(np.nansum(u * u) * np.nansum(w * w)))
            nrm = lambda u: float(np.sqrt(np.nansum(u * u)))
            al = "; ".join(f"{b} {rr[f'{b}_align_{pl}|full']:.0f}/{rr[f'{b}_align_{pl}|bunchbpm']:.0f}/"
                           f"{mJ[ax][f'{b}_align_{pl}']:.0f}" for b in BPMS)
            cs = (f"{nrm(c) / nrm(s_):5.2f} {cos(c, s_):5.2f}" if np.isfinite(s_).all() else "  -     -  ")
            print(f"  {ax:13s} {cs}   coll/energy {nrm(c) / nrm(e):5.2f} {cos(c, e):5.2f}   "
                  f"{cos(e, mv):5.2f} {nrm(e) / nrm(mv):5.2f}   align full / bunch BPM / model: {al}")
        del m, p
        torch.cuda.empty_cache()
    out = REPO / "results/stageG/slicebpm/collimator_score.json"
    out.write_text(json.dumps(report, default=float))
    print(out)


if __name__ == "__main__":
    main()
