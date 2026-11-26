"""Shot-to-shot noise of the quantities a sextupole-mover Jacobian measurement would use (Ryan 11-26; the noise floor
for scripts/stageG_mover_jacobian.py's step sizes). Read-only on the DAQ files.

DTOTR2, TCAV-off shots (E300 runs 15668 / 15671 / 15673: the off shots of every step; E331 16035: a TCAV-off run),
deployed preprocessing without the row correction (it would remove the bend being measured): per shot
  row curve     x centroid of each of NROW row bins over the step's beam (rows = energy), screen um
  bands         the two energy bands split at the valley of the step's mean y projection: each band's x centroid,
                its x-over-row slope (screen um per screen um), and the difference of the two band centroids
Within-step standard deviation over the shots of a step, then the median over steps.

IP orbit (E300 runs only; E331's DAQ files carry no BPMs): BPMs 3156 (M5FF, before the IP) and 3218 (M0EX, after
Q0D), per shot, mapped to x, x', y, y' at the IP (MIP) with the fitted E300 model's linear optics (finite-difference
transfer maps through its Cheetah segment). Within-step standard deviation, median over steps.

  cd xtcav-gpsr-tuning && XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    PYTHONPATH=$PWD/src python scripts/stageG_mover_noise.py
-> results/stageG/mover_jacobian/noise.json
"""
import json
import sys
from pathlib import Path

import cheetah
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from xtcav_gpsr_tuning.targets_real import load_dataset  # noqa: E402

PX_UM = 30.5
NROW = 24
RUNS = ["TEST_15668", "E300_15671", "E300_15673", "E331_16035"]   # 15668 is TEST_15668 in the DAQ
E300_PROBE = "data/s2e_efb_probe_E300_nolatent_norowcorr_r3"


def frame_stats(img, r_edges, cut):
    w_row = img.sum(1)
    x = np.arange(img.shape[1]) * PX_UM
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = (img * x).sum(1) / w_row
    rows = np.arange(img.shape[0])
    curve = []
    for i in range(NROW):
        s = (rows >= r_edges[i]) & (rows < r_edges[i + 1]) & (w_row > 0)
        curve.append(np.average(xc[s], weights=w_row[s]) if s.any() and w_row[s].sum() > 0 else np.nan)
    out = {"curve": np.array(curve)}
    for name, s in (("low", rows < cut), ("high", rows >= cut)):
        s = s & (w_row > 0)
        if w_row[s].sum() <= 0:
            out[f"x_{name}"] = out[f"slope_{name}"] = np.nan
            continue
        wr, r, xr = w_row[s], rows[s] * PX_UM, xc[s]
        mx, mr = np.average(xr, weights=wr), np.average(r, weights=wr)
        out[f"x_{name}"] = mx
        out[f"slope_{name}"] = np.average((r - mr) * (xr - mx), weights=wr) / np.average((r - mr) ** 2, weights=wr)
    out["align"] = out["x_high"] - out["x_low"]
    return out


def dtotr2_noise(name):
    ds, cls, sps, a, _ = load_dataset(name)
    off = np.asarray(cls.get("ix_off", []), int) if isinstance(cls, dict) else np.array([], int)
    if off.size == 0:                       # a TCAV-off run: every shot
        off = np.arange(len(sps))
    per_step = {}
    for st in np.unique(sps[off]):
        ix = off[sps[off] == st]
        if ix.size < 3:
            continue
        imgs = [np.clip(np.asarray(a.get_image(int(i)).data, float), 0, None) for i in ix]
        imgs = [im for im in imgs if im.sum() > 0]
        if len(imgs) < 3:
            continue
        mean = np.mean(imgs, 0)
        proj = mean.sum(1)
        cw = np.cumsum(proj) / proj.sum()
        r0, r1 = np.searchsorted(cw, 0.01), np.searchsorted(cw, 0.99)
        r_edges = np.linspace(r0, r1 + 1, NROW + 1)
        sm = np.convolve(proj, np.ones(5) / 5, "same")
        lo_, hi_ = np.searchsorted(cw, 0.15), np.searchsorted(cw, 0.85)
        cut = lo_ + int(np.argmin(sm[lo_:hi_])) if hi_ > lo_ else (r0 + r1) // 2
        stats = [frame_stats(im, r_edges, cut) for im in imgs]
        rec = {"n": len(stats)}
        for k in ("x_low", "x_high", "slope_low", "slope_high", "align"):
            rec[k] = float(np.nanstd([s[k] for s in stats], ddof=1))
        cv = np.array([s["curve"] for s in stats])
        rec["curve_rms_std"] = float(np.sqrt(np.nanmean(np.nanstd(cv, 0, ddof=1) ** 2)))
        cvc = cv - np.nanmean(cv, 1, keepdims=True)          # the curve's shape, each shot's mean x removed
        rec["curve_shape_rms_std"] = float(np.sqrt(np.nanmean(np.nanstd(cvc, 0, ddof=1) ** 2)))
        per_step[int(st)] = rec
    keys = [k for k in next(iter(per_step.values())) if k != "n"]
    return {"steps": len(per_step), "shots_per_step_median": float(np.median([r["n"] for r in per_step.values()])),
            "median_std": {k: float(np.nanmedian([r[k] for r in per_step.values()])) for k in keys}, "per_step": per_step}


def ip_maps():
    """2x2 maps (x, x') per plane: M5FF -> MIP and M5FF -> M0EX, from the fitted E300 model's segment."""
    import stageF_score_bmad_probe as S
    pt = json.loads((REPO / E300_PROBE / "probe.json").read_text())["points"]["fit"]
    m, _, _, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=m.base.device)
    flat = list(m.s.segment.flattened().elements)
    names = [e.name.upper() for e in flat]
    i5, iip, i0 = names.index("M5FF"), names.index("MIP"), names.index("M0EX")
    E = float(m.E_ref)

    def rmat(a, b):
        seg = cheetah.Segment(flat[a + 1:b + 1])
        eps = 1e-6
        p = torch.zeros(5, 7, dtype=torch.float64, device=m.base.device)
        p[:, 6] = 1.0
        for j in range(4):
            p[j + 1, j] = eps
        beam = cheetah.ParticleBeam(particles=p.unsqueeze(0), energy=torch.tensor(E, dtype=torch.float64, device=p.device),
                                    particle_charges=torch.full((1, 5), 1e-15, dtype=torch.float64, device=p.device))
        q = seg.track(beam).particles[0]
        return ((q[1:5, :4] - q[0, :4]) / eps).T.cpu().numpy()          # R[i, j] = d out_i / d in_j

    return rmat(i5, iip), rmat(i5, i0)


def bpm_noise(name, R_ip, R_0):
    ds, cls, sps, a, _ = load_dataset(name)
    g = lambda pv: np.asarray(ds.getScalar("BSA_List_S20", pv), float) * 1e-3           # mm -> m
    x5, y5, x0, y0 = g("BPMS_LI20_3156_X"), g("BPMS_LI20_3156_Y"), g("BPMS_LI20_3218_X"), g("BPMS_LI20_3218_Y")
    tm = np.asarray(ds.getScalar("BSA_List_S20", "BPMS_LI20_3156_TMIT"), float)
    good = tm > 0.8 * np.nanmedian(tm)                       # shots with the full charge (low-TMIT shots read wild)
    out = {}
    for p, (u5, u0, i) in {"x": (x5, x0, 0), "y": (y5, y0, 2)}.items():
        # u0 = R0[i,i] u5 + R0[i,i+1] u5'  ->  u5'; then IP = R_ip (u5, u5')
        up5 = (u0 - R_0[i, i] * u5) / R_0[i, i + 1]
        out[f"ip_{p}"] = R_ip[i, i] * u5 + R_ip[i, i + 1] * up5
        out[f"ip_{p}p"] = R_ip[i + 1, i] * u5 + R_ip[i + 1, i + 1] * up5
        out[f"bpm3156_{p}"], out[f"bpm3218_{p}"] = u5, u0
    rec = {}
    for k, v in out.items():                                  # within-step spread: std and robust (1.4826 MAD)
        sd, mad = [], []
        for st in np.unique(sps):
            s = v[(sps == st) & good]
            s = s[np.isfinite(s)]
            if s.size >= 10:
                sd.append(np.std(s, ddof=1))
                mad.append(1.4826 * np.median(np.abs(s - np.median(s))))
        rec[k] = float(np.median(sd)) * 1e6                   # um / urad
        rec[k + "_robust"] = float(np.median(mad)) * 1e6
    return rec


def main():
    res = {"dtotr2": {}, "ip_bpm": {}}
    for r in RUNS:
        print(r, "DTOTR2", flush=True)
        try:
            res["dtotr2"][r] = dtotr2_noise(r)
        except Exception as e:  # noqa: BLE001
            res["dtotr2"][r] = {"error": repr(e)}
    R_ip, R_0 = ip_maps()
    res["maps"] = {"M5FF_to_MIP": R_ip.tolist(), "M5FF_to_M0EX": R_0.tolist()}
    for r in RUNS[:3]:
        print(r, "BPM", flush=True)
        res["ip_bpm"][r] = bpm_noise(r, R_ip, R_0)
    out = REPO / "results/stageG/mover_jacobian/noise.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    for r, v in res["dtotr2"].items():
        print(r, v.get("steps"), v.get("shots_per_step_median"), v.get("median_std", v.get("error")))
    for r, v in res["ip_bpm"].items():
        print(r, v)
    print(out)


if __name__ == "__main__":
    main()
