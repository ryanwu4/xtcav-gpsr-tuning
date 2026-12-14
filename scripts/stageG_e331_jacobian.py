"""Stage G identifiability study (Ryan 11-08): which directions of the machine inputs do the E331 images pin down?
(Since 11-22 for the session of any single-session fit; a session with both streak signs per step, E300, enters with
both images of each row.)

Central finite differences of the fit's own E331 images (from-scratch MFFF model, the streak-bounded E331 fit's
configuration) at its prior state (stageF_make_bmad_probe.reset: input pulls, per-run L2 / L1 shifts and scan gains
zeroed; session offsets, streak, energy scale and blur kept), as identifiability.jacobian_svd does for one run:
  inputs      the 41 fitted machine inputs in prior-sigma units (34 surrogate inputs, 7 FF segment settings), eps 0.25
  nuisances   every other fitted parameter (per-run L2 / L1 shifts and scan gains, session offsets, streak, energy
              scale, blur, spectrometer quad tweaks), each element perturbed in its own raw units
Images: the target slot's streaked image per row (the off image for the TCAV-off run), every 2nd pixel. With
J = [J_in, J_nu], the inputs' information after the free nuisances absorb what they can is the Schur complement
S = G_ii - G_in G_nn^+ G_ni of G = J^T J. Identified directions: eigenvectors of S with singular value
sqrt(eig) >= CUT x the largest (CUT 0.05, Stage D2's pre-registered cut). Also the plain SVD of J_in.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageG_e331_jacobian.py
-> results/stageG/identifiability/E331_scratch_prior.{json,npz}, subspace_cut0.05.json (for run_stageE_fit --subspace)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from stageF_make_bmad_probe import fit_session, reset  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "identifiability"
EPS_RAW = {"l2_shift_deg": 0.25, "l1_shift_deg": 0.25, "l2_gain_m1": 0.01, "l2_session_deg": 0.25,
           "l1_session_deg": 0.25, "veff_frac": 0.01, "log_nu_y": 0.01, "blur_u": 0.05, "dtr": 0.002,
           "sign_v_frac": 0.1}


def set_pull(m, j, pull):
    """delta_raw[j] such that knob j sits `pull` prior sigma from its base row (inside the tanh box)."""
    d = float(pull) * float(m.s.sigma_norm[j])
    if d == 0.0:
        m.delta_raw[j] = 0.0
        return
    lo = getattr(m.s, "bound_lo", None)
    b = float(m.s.bound_hi[j] if d >= 0 else m.s.bound_lo[j]) if lo is not None else float(m.s.bound_norm[j])
    m.delta_raw[j] = float(np.arctanh(np.clip(d / b, -0.999, 0.999)))


def set_ff_pull(m, j, pull):
    """ff_pull[j] such that FF setting j sits `pull` prior sigma from its centre (inside its tanh bound, if it has one)."""
    b = getattr(m, "ff_bound", None)
    if b is not None and bool(torch.isfinite(b[j])):
        pull = float(b[j]) * float(np.arctanh(np.clip(float(pull) / float(b[j]), -0.999, 0.999)))
    m.ff_pull[j] = float(pull)


@torch.no_grad()
def images(m, slots, rows, chunk, ds=2, with_off=0.0):
    """Per row the streaked target slots' images (the off image for a TCAV-off row), every ds-th pixel; with_off > 0
    (D1203, off images fitted at every step) also the off image times with_off (its weight against one streaked image
    in the fit's loss: w_off 0.1 per row against two streaked images per row = 0.2)."""
    out = []
    for lo in range(0, len(rows), chunk):
        r = rows[lo:lo + chunk]
        imgs, _, off = m.forward_full(rows=r)
        for k, i in enumerate(r):
            im = off[k] if not slots[i] else torch.cat([imgs[s, k] for s in slots[i]], 0)
            if with_off and slots[i]:
                im = torch.cat([im, with_off * off[k]], 0)
            out.append(im[::ds, ::ds].reshape(-1))
    return torch.stack(out).float().cpu()                      # (len(rows), npix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="results/stageE/fits/E331_G_scratch_vb10.json")
    ap.add_argument("--tag", default="E331_scratch_prior")
    ap.add_argument("--state", choices=["reset", "fitted"], default="reset")
    ap.add_argument("--eps", type=float, default=0.25, help="input step, prior sigma")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--cut", type=float, nargs="+", default=[0.05, 0.1, 0.02])
    ap.add_argument("--smoke", action="store_true", help="code-path check: 3 inputs, 2 FF settings, 4 nuisances")
    ap.add_argument("--with-off", type=float, default=0.0, help="also the off image of streaked rows, times this weight (D1203: 0.2)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads((REPO / a.fit).read_text())
    F.configure_from_fit(d)
    _, _, models, tgts, metas, runs_of = F.make_models([fit_session(REPO / a.fit)], "A", "win", "cuda")
    F.load_state(models, min(d["fits"], key=lambda q: q["final_img_loss"])["state"])
    m, t = models[0], tgts[0]
    if a.state == "reset":
        with torch.no_grad():
            reset(m)
    B = m.base.shape[0]
    has = (t["images"].sum(dim=(-2, -1)) > 0)                   # (2, B)
    slots = [[int(s) for s in torch.nonzero(has[:, i]).flatten()] for i in range(B)]      # [] = TCAV-off row
    assert len({len(s) for s in slots if s}) <= 1, "rows with one and with two streaked targets in one session"
    run_idx = m.run_idx.cpu().numpy() if hasattr(m, "run_idx") and m.run_idx is not None else np.zeros(B, int)
    all_rows = list(range(B))
    t0 = time.time()
    base_img = images(m, slots, all_rows, a.chunk, with_off=a.with_off)
    print(f"{B} rows, {base_img.shape[1]} px each; one forward {time.time() - t0:.1f} s", flush=True)
    names_in, _ = F.input_pulls(m)
    n_cnf = len(m.s.fit_knobs)
    cols, names = [], []

    def column(apply, rows):
        apply(+1)
        ip = images(m, slots, rows, a.chunk, with_off=a.with_off)
        apply(-1)
        im = images(m, slots, rows, a.chunk, with_off=a.with_off)
        apply(0)
        c = torch.zeros_like(base_img)
        c[rows] = (ip - im) / 2.0
        return c.reshape(-1)

    with torch.no_grad():
        p_in = F.input_pulls(m)[1].detach().cpu().numpy()          # current pulls (0 at the prior state)
        for j in range(3 if a.smoke else n_cnf):                 # surrogate inputs, prior sigma units
            # an input whose range ends at its base row on one side (D1203: S1ER - S1EL at the trained edge) gets the
            # one-sided difference into its open side (the steps 0 and 2 eps away, divided by 2 eps as the others)
            sh = (-1 if float(m.s.bound_hi[j]) == 0.0 else 1 if float(m.s.bound_lo[j]) == 0.0 else 0) \
                if getattr(m.s, "bound_lo", None) is not None else 0
            if sh:
                print(f"{names_in[j]}: one-sided difference ({'down' if sh < 0 else 'up'})", flush=True)
            cols.append(column(lambda s, j=j, sh=sh: set_pull(m, j, p_in[j] + (s + sh * (s != 0)) * a.eps), all_rows) / a.eps)
            names.append(names_in[j])
        for j in range(2 if a.smoke else len(names_in) - n_cnf):  # FF segment settings, prior sigma units
            def ff(s, j=j):
                set_ff_pull(m, j, float(p_in[n_cnf + j]) + s * a.eps)
            cols.append(column(ff, all_rows) / a.eps)
            names.append(names_in[n_cnf + j])
        print(f"inputs done ({time.time() - t0:.0f} s)", flush=True)
        nu_names = []
        for pname, p in m.named_parameters():
            if not p.requires_grad or pname in ("delta_raw", "ff_pull"):
                continue
            if pname not in EPS_RAW:
                print(f"  fitted parameter {pname} {tuple(p.shape)} not perturbed (no step size)", flush=True)
                continue
            p0 = p.detach().clone()
            eps = EPS_RAW[pname]
            for e in range(min(p.numel(), 1) if a.smoke else p.numel()):
                if pname in ("l2_shift_deg", "l1_shift_deg") or (pname == "l2_gain_m1" and p.numel() > 1):
                    rows = [i for i in all_rows if run_idx[i] == e]
                else:
                    rows = all_rows

                def nu(s, p=p, p0=p0, e=e, eps=eps):
                    flat = p.view(-1)
                    flat[e] = p0.view(-1)[e] + s * eps
                cols.append(column(nu, rows) / eps)
                nu_names.append(f"{pname}[{e}]")
        print(f"nuisances done: {len(nu_names)} ({time.time() - t0:.0f} s)", flush=True)
    J = torch.stack(cols, 1).double()                            # (rows * px, n_in + n_nu)
    G = (J.T @ J).numpy()
    n = len(names)
    Gii, Gin, Gnn = G[:n, :n], G[:n, n:], G[n:, n:]
    S = Gii - Gin @ np.linalg.pinv(Gnn, rcond=1e-10) @ Gin.T
    res = {"fit": a.fit, "state": a.state, "eps": a.eps, "names": names, "nuisances": nu_names,
           "n_rows": B, "n_px": int(base_img.shape[1])}
    for key, M in (("marginal", S), ("plain", Gii)):
        w, V = np.linalg.eigh((M + M.T) / 2)
        o = np.argsort(w)[::-1]
        w, V = np.clip(w[o], 0, None), V[:, o]
        s = np.sqrt(w)
        res[key] = {"singular_values": s.tolist(), "relative": (s / s[0]).tolist()}
        for cut in a.cut:
            k = int((s >= cut * s[0]).sum())
            lev = np.sqrt(((V[:, :k] * s[:k]) ** 2).sum(1))
            res[key][f"cut{cut:g}"] = {"k": k, "leverage": dict(zip(names, (lev / lev.max()).tolist()))}
            if key == "marginal":
                (OUT / f"subspace_{a.tag}_cut{cut:g}.json").write_text(json.dumps(
                    {"names": names, "directions": V[:, :k].tolist(), "singular_values": s[:k].tolist(), "cut": cut,
                     "source": a.tag}, indent=1))
        np.savez(OUT / f"{a.tag}_{key}_eig.npz", s=s, V=V, names=np.array(names))
    np.savez(OUT / f"{a.tag}_gram.npz", G=G, names=np.array(names + nu_names))
    if a.smoke:
        print("smoke: names", names, "nuisances", nu_names)
        return
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    for key in ("marginal", "plain"):
        r = res[key]
        print(f"{key}: relative singular values " + " ".join(f"{x:.3f}" for x in r["relative"][:15]), flush=True)
        for cut in a.cut:
            lev = r[f"cut{cut:g}"]["leverage"]
            top = sorted(lev.items(), key=lambda kv: -kv[1])[:10]
            print(f"  cut {cut:g}: k = {r[f'cut{cut:g}']['k']}; leverage " + ", ".join(f"{k} {v:.2f}" for k, v in top), flush=True)
    print(f"-> {OUT / (a.tag + '.json')} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
