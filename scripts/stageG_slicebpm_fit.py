"""Dry run (Ryan 12-03): fit the 8 BC20 mover offsets to one slice BPM scan with the surrogate, the rest of the
machine held at a fitted reference state (the LPS of another day: the result is a test of the pipeline, not of today's
machine). Per shot s of the scan (stageG_slicebpm_data.py): the model's x, y at BPMs 3156 (M5FF) and 3218 (M0EX) are
the charge-weighted means of the particles within +-window/2 of the shot's energy (BPM 2445) after an energy shift
that lines up the model's charge-per-window profile with the measured charge per shot (fitted once, at the start).
  loss = sum_s,k ((meas - model - offset_k) / noise_k)^2 + sum_j ((mover_j) / 1 mm)^2
offset_k: one constant per BPM channel (BPM offsets, orbit), solved exactly; noise_k: the scan's robust per-shot
spread; prior 0 +- 1 mm on the physical offsets (Ryan 11-25). Q0D from the file. Random restarts (Ryan 11-25): start 0
= the reference state's movers, the others drawn from the prior. The surrogate bins the full beam; the scan collimates
(witness-end x differs by 100-200 um in Bmad, stageG_slicebpm_collimator_score.py): --no-witness-x drops those.

  XTCAV_TWOBUNCH_ROOT=../twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src:$PWD/scripts \\
    python scripts/stageG_slicebpm_fit.py FILE.h5 [--state E331_16021_37] [--restarts 6] [--no-witness-x] [--tag v1]
-> results/stageG/slicebpm/fit_<tag>.json, fit_<tag>.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import stageF_score_bmad_probe as S
from stageG_slicebpm_data import load, summarise
from stageG_slicebpm_model import STATES, BPMProbe
from stageG_mover_jacobian import MOVERS
from xtcav_gpsr_tuning.segment import set_quads_kG

REPO = Path(__file__).resolve().parents[1]
CH = [("x1", "bpm3156", 0), ("x2", "bpm3218", 0), ("y1", "bpm3156", 1), ("y2", "bpm3218", 1)]
PRIOR_M = 1e-3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--state", default="E331_16021_37")
    ap.add_argument("--restarts", type=int, default=6)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--window-GeV", type=float, default=0.041, help="jaw gap 0.3 mm x 0.138 GeV/mm (scan's E vs jaw)")
    ap.add_argument("--cut-GeV", type=float, default=9.93)
    ap.add_argument("--no-witness-x", action="store_true")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    dev = "cuda"
    data, meta = load(a.file)
    noise = {k: v["noise_robust"] for k, v in summarise(data, meta, a.cut_GeV)["q"].items()}
    ok = np.isfinite(data["energy"]) & np.isfinite(data["x1"])
    E = torch.tensor(data["energy"][ok], dtype=torch.float64, device=dev)
    Qs = torch.tensor(data["charge"][ok], dtype=torch.float64, device=dev)
    meas = torch.tensor(np.stack([data[k][ok] * 1e3 for k, _, _ in CH]), dtype=torch.float64, device=dev)   # um
    sig = torch.tensor([noise[k] for k, _, _ in CH], dtype=torch.float64, device=dev)[:, None]
    use = torch.ones_like(meas, dtype=torch.bool)
    if a.no_witness_x:
        use[:2] &= E[None] >= a.cut_GeV

    probe, run, step = STATES[a.state]
    pt = json.loads((REPO / "data" / probe / "probe.json").read_text())["points"]["fit"]
    m, _, pos, _ = S.build(REPO / pt["fit"], pt["state"], dev)
    p = BPMProbe(m, m.knobs().detach()[[pos[(run, step)]]].clone(), a.n)
    set_quads_kG(m.s.segment, {"Q0D": float(meta["machine_state"]["Q0D_BACT_kG"])}, float(m.E_ref))
    base_m = p.base_m.to(dev)                                     # physical movers of the reference state (m)
    lo, hi = torch.tensor(p.lo_m, device=dev), torch.tensor(p.hi_m, device=dev)

    def particles(u):
        beam, qd, qw = m._beam(p.knobs(u), None)
        for i, (quad, k1b) in enumerate(zip(m._quads, m._k1_base)):
            quad.k1 = k1b * (1.0 + m.dtr[i])
        m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=dev)
        q = torch.cat([qd[0], qw[0]])
        at = {b: seg.track(beam).particles[0] for b, seg in p.segs.items()}
        return at, q

    with torch.no_grad():                                        # energy shift: line up the witness, once
        at0, q0 = particles(torch.zeros(8, dtype=torch.float64, device=dev))
        Ep = float(m.E_ref) * (1 + at0["bpm3156"][:, 5]) / 1e9   # GeV
        nd = m.n                                                 # drive particles first (J.Probe sets m.n)
        e_wit_model = float((Ep[nd:] * q0[nd:]).sum() / q0[nd:].sum())
        peak = Qs > 0.5 * Qs.max()                               # the witness: the charge-dense low-energy end
        e_wit_scan = float((E[peak] * Qs[peak]).sum() / Qs[peak].sum())
        shift = e_wit_model - e_wit_scan
        W = ((Ep[None] - (E[:, None] + shift)).abs() < a.window_GeV / 2).double()   # fixed: movers do not move delta
        Wq = W * q0[None]
        nwin = (W > 0).sum(1)
        g = W @ q0 * 1e9
        amp = float((g * Qs).sum() / (g * g).sum())             # diagnostic only: model / scan charge per window
    print(f"witness energy model {e_wit_model:.3f} / scan {e_wit_scan:.3f} GeV", flush=True)
    print(f"energy shift {shift:+.3f} GeV (model = scan + shift), charge scale {amp:.2f}, particles per window "
          f"{int(nwin.min())}-{int(nwin.max())}", flush=True)

    def model_obs(u):
        at, _ = particles(u)
        return torch.stack([(Wq @ at[b][:, i]) / Wq.sum(1) * 1e6 for _, b, i in CH])

    def loss_of(u):
        r = meas - model_obs(u)
        r = torch.where(use, r, torch.zeros_like(r))
        off = r.sum(1, keepdim=True) / use.sum(1, keepdim=True)
        res = torch.where(use, (r - off) / sig, torch.zeros_like(r))
        chi2 = (res ** 2).sum()
        prior = (((base_m + u) / PRIOR_M) ** 2).sum()
        return chi2 + prior, chi2, res, off

    g = torch.Generator().manual_seed(20261203)
    fits = []
    for k in range(a.restarts + 1):
        if k == 0:
            u0 = torch.zeros(8, dtype=torch.float64)
        else:
            draw = torch.randn(8, generator=g, dtype=torch.float64) * PRIOR_M
            u0 = draw.to(dev).clamp(lo, hi).cpu() - base_m.cpu()
        u = u0.clone().to(dev).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=2e-5)
        for it in range(a.iters):
            opt.zero_grad()
            L, chi2, _, _ = loss_of(u)
            L.backward()
            opt.step()
            with torch.no_grad():
                u.copy_(torch.minimum(torch.maximum(base_m + u, lo), hi) - base_m)
        with torch.no_grad():
            L, chi2, res, off = loss_of(u)
        mv = (base_m + u).detach().cpu().numpy() * 1e6
        rms = torch.sqrt((res ** 2).sum(1) / use.sum(1)).cpu().numpy()
        fits.append({"restart": k, "loss": float(L), "chi2_per_point": float(chi2) / int(use.sum()),
                     "movers_um": mv.tolist(), "start_um": ((base_m.cpu() + u0) * 1e6).numpy().tolist(),
                     "res_rms_over_noise": dict(zip([c for c, _, _ in CH], rms.tolist())),
                     "offsets_um": off[:, 0].cpu().numpy().tolist()})
        print(f"restart {k}: loss {float(L):9.1f} chi2/pt {fits[-1]['chi2_per_point']:6.2f} movers um "
              f"{np.round(mv).astype(int).tolist()} | res/noise {np.round(rms, 2).tolist()}", flush=True)

    bestk = min(range(len(fits)), key=lambda i: fits[i]["loss"])
    ub = torch.tensor(np.array(fits[bestk]["movers_um"]) * 1e-6, dtype=torch.float64, device=dev) - base_m
    Jw = torch.autograd.functional.jacobian(lambda v: (torch.where(use, model_obs(v), torch.zeros_like(meas)) / sig).flatten(), ub)
    Jw = Jw.detach().cpu().numpy() * 1e-6                           # per um
    Jw = np.vstack([Jw, np.eye(8) / (PRIOR_M * 1e6)])               # the prior
    U, s, Vt = np.linalg.svd(Jw, full_matrices=False)
    spread = np.array([f["movers_um"] for f in fits]).std(0)
    print("posterior 1-sigma along principal directions (um):", np.round(1 / s, 1).tolist())
    for i in range(8):
        lead = np.argsort(-np.abs(Vt[i]))[:3]
        print(f"  dir {i}: sigma {1 / s[i]:7.1f} um  " + ", ".join(f"{MOVERS[j][:7]} {Vt[i, j]:+.2f}" for j in lead))
    print("restart spread per mover (um):", dict(zip([x[:7] for x in MOVERS], np.round(spread).astype(int).tolist())))
    out = REPO / f"results/stageG/slicebpm/fit_{a.tag}.json"
    out.write_text(json.dumps({"file": a.file, "state": a.state, "q0d_kG": meta["machine_state"]["Q0D_BACT_kG"],
                               "energy_shift_GeV": shift, "charge_scale": amp, "window_GeV": a.window_GeV,
                               "no_witness_x": a.no_witness_x, "noise_um": noise, "reference_movers_um": (base_m.cpu().numpy() * 1e6).tolist(),
                               "fits": fits, "best": bestk, "posterior_sigma_um": (1 / s).tolist(), "directions": Vt.tolist()}))
    with torch.no_grad():
        c0 = model_obs(torch.zeros(8, dtype=torch.float64, device=dev)).cpu().numpy()
        cb = model_obs(ub).cpu().numpy()
        _, _, _, offb = loss_of(ub)
        _, _, _, off0 = loss_of(torch.zeros(8, dtype=torch.float64, device=dev))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    En = E.cpu().numpy()
    for i, (k, b, _) in enumerate(CH):
        ax[i].scatter(En, meas[i].cpu().numpy(), s=8, c="k", label="scan")
        o = np.argsort(En)
        ax[i].plot(En[o], c0[i][o] + float(off0[i]), "C0-", label="reference movers")
        ax[i].plot(En[o], cb[i][o] + float(offb[i]), "C3-", label="fitted movers")
        ax[i].set_title(f"{k} ({b})")
        ax[i].set_xlabel("slice energy (GeV, BPM 2445)")
        ax[i].set_ylabel("um (model + fitted BPM offset)")
    ax[0].legend(fontsize=8)
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print(out)


if __name__ == "__main__":
    main()
