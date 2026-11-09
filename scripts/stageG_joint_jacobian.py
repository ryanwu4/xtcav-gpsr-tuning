"""Stage G identifiability study (Ryan 11-09): which input directions do the E300 and E331 images pin down together,
for a shared-state (variant A) joint fit?

Variant A shares the raw machine inputs (delta_raw) across the two days, except the session knobs (cathode charge,
laser delay, two pulse lengths: each day's own delta_sess_raw) and the FF settings (each day's ff_pull); the
spectrometer quad tweaks (dtr) and the blur are shared too. Joint input coordinates q (run_stageE_fit.subspace_pulls):
the E331 model's 41 input pulls (shared knobs in E331 prior-sigma units), then the E300 model's session knobs and FF
settings ("E300:<name>"). Every other fitted parameter is a nuisance, per day, or shared (dtr, blur_u).

G = J^T J adds over the two days' images. The E331 part is stageG_e331_jacobian.py's Gram at the same prior state
(results/stageG/identifiability/E331_scratch_prior_gram.npz, reused); this script computes the E300 part the same way
(central differences, eps 0.25 sigma; every 2nd pixel; both TCAV signs of an E300 step, the off image for an off
row), at the E300 prior state (the from-scratch MFFF model's joint fit E300+E331_B_G_scratch_vb10's E300 nuisances,
inputs and per-run settings reset), then marginalizes all nuisances (Schur complement) and cuts as before.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageG_joint_jacobian.py [--smoke]
-> results/stageG/identifiability/joint_scratch_prior.json, subspace_joint_scratch_prior_cut{0.05,0.1,0.02}.json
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
from stageF_make_bmad_probe import reset  # noqa: E402
from stageG_e331_jacobian import EPS_RAW  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "identifiability"


def set_pull(m, j, pull):
    """Input j of model m at `pull` prior sigma from its base row: delta_sess_raw for a session knob, else delta_raw."""
    d = float(pull) * float(m.s.sigma_norm[j])
    b = float(m.s.bound_hi[j] if d >= 0 else m.s.bound_lo[j])
    raw = m.delta_sess_raw if bool(m.sess_mask[j]) else m.delta_raw
    raw[j] = float(np.arctanh(np.clip(d / b, -0.999, 0.999)))


@torch.no_grad()
def images(m, t, rows, chunk, ds=2):
    """Per row: the streaked images of every sign with a target, else the off image; flattened, every ds-th pixel."""
    has = t["images"].sum(dim=(-2, -1)) > 0                       # (2, B)
    out = []
    for lo in range(0, len(rows), chunk):
        r = rows[lo:lo + chunk]
        imgs, _, off = m.forward_full(rows=r)
        for k, i in enumerate(r):
            sl = [s for s in (0, 1) if bool(has[s, i])]
            ims = [imgs[s, k] for s in sl] if sl else [off[k]]
            out.append(torch.cat([im[::ds, ::ds].reshape(-1) for im in ims]))
    return torch.cat(out).float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="results/stageE/fits/E300+E331_B_G_scratch_vb10.json",
                    help="configuration and E300 nuisances (its E300 state, reset)")
    ap.add_argument("--e331-fit", default="results/stageE/fits/E331_G_scratch_vb10.json",
                    help="E331 nuisances: the state the E331 Gram was computed at")
    ap.add_argument("--e331-gram", default="results/stageG/identifiability/E331_scratch_prior_gram.npz")
    ap.add_argument("--tag", default="joint_scratch_prior")
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--cut", type=float, nargs="+", default=[0.05, 0.1, 0.02])
    ap.add_argument("--smoke", action="store_true", help="code-path check: 3 inputs, 2 nuisances, nothing written")
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    F.configure_from_fit(d)
    _, _, models, tgts, metas, runs_of = F.make_models(["E300", "E331"], "A", "win", "cuda")
    m3, m1 = models
    e3 = min(d["fits"], key=lambda q: q["final_img_loss"])["state"][0]
    e1 = min(json.loads((REPO / a.e331_fit).read_text())["fits"], key=lambda q: q["final_img_loss"])["state"][0]
    F.load_state([m3], [e3])                                       # E300 first: the shared dtr / blur end as E331's
    F.load_state([m1], [e1])
    with torch.no_grad():
        for m in models:
            reset(m)
    assert m3.delta_raw is m1.delta_raw and m3.dtr is m1.dtr and m3.blur_u is m1.blur_u, "variant A sharing"
    t3 = tgts[0]
    B = m3.base.shape[0]
    rows = list(range(B))
    run_idx = m3.run_idx.cpu().numpy()
    t0 = time.time()
    base = images(m3, t3, rows, a.chunk)
    print(f"E300: {B} rows, {base.numel()} px; one forward {time.time() - t0:.1f} s", flush=True)
    qn, q0 = F.subspace_pulls(models)
    q0 = q0.detach().cpu().numpy()
    assert np.allclose(q0, 0.0, atol=1e-9), "not at the prior state"
    n1 = len(F.input_pulls(m1)[0])                                 # the E331 model's 41 inputs come first
    nc1 = len(m1.s.fit_knobs)
    cols, names = [], []
    # pixel offsets of each E300 row in the flattened image vector (a row has one or two images)
    has = t3["images"].sum(dim=(-2, -1)) > 0
    nimg = [max(1, int(has[:, i].sum())) for i in rows]
    px = base.numel() // sum(nimg)
    assert px * sum(nimg) == base.numel()
    lens = [k * px for k in nimg]
    offs = np.concatenate([[0], np.cumsum(lens)])

    def col_rows(apply, rr):
        apply(+1)
        ip = images(m3, t3, rr, a.chunk)
        apply(-1)
        im = images(m3, t3, rr, a.chunk)
        apply(0)
        c = torch.zeros_like(base)
        pos = 0
        for i in rr:
            c[offs[i]:offs[i + 1]] = (ip[pos:pos + lens[i]] - im[pos:pos + lens[i]]) / 2.0
            pos += lens[i]
        return c

    with torch.no_grad():
        for j, name in enumerate(qn[:3] if a.smoke else qn):        # inputs, joint pull units
            if j < nc1:                                             # an E331 surrogate input
                if bool(m1.sess_mask[j]):
                    c = torch.zeros_like(base)                      # E331's own session knob: E300 does not see it
                else:
                    c = col_rows(lambda s, j=j: set_pull(m1, j, s * a.eps), rows) / a.eps
            elif j < n1:                                            # E331 FF setting: not E300's
                c = torch.zeros_like(base)
            elif name.startswith("E300:ff:"):
                k = [f"ff:{x}" for x in m3.ff_keys].index(name[len("E300:"):])

                def ff(s, k=k):
                    m3.ff_pull[k] = s * a.eps
                c = col_rows(ff, rows) / a.eps
            else:                                                   # E300 session knob
                k = list(m3.s.fit_knobs).index(name[len("E300:"):])
                c = col_rows(lambda s, k=k: set_pull(m3, k, s * a.eps), rows) / a.eps
            cols.append(c)
            names.append(name)
        print(f"inputs done ({time.time() - t0:.0f} s)", flush=True)
        shared = {id(m1.dtr): "dtr", id(m1.blur_u): "blur_u"}
        nu = []
        for pname, p in m3.named_parameters():
            if not p.requires_grad or pname in ("delta_raw", "delta_sess_raw", "ff_pull"):
                continue
            if pname not in EPS_RAW:
                print(f"  E300 fitted parameter {pname} {tuple(p.shape)} not perturbed (no step size)", flush=True)
                continue
            pre = "shared" if id(p) in shared else "E300"
            p0, eps = p.detach().clone(), EPS_RAW[pname]
            for e in range(min(p.numel(), 1) if a.smoke else p.numel()):
                per_run = pname in ("l2_shift_deg", "l1_shift_deg") or (pname == "l2_gain_m1" and p.numel() > 1)
                rr = [i for i in rows if run_idx[i] == e] if per_run else rows

                def f(s, p=p, p0=p0, e=e, eps=eps):
                    p.view(-1)[e] = p0.view(-1)[e] + s * eps
                cols.append(col_rows(f, rr) / eps)
                nu.append(f"{pre}:{pname}[{e}]")
            if a.smoke and len(nu) >= 2:
                break
        print(f"E300 nuisances done: {len(nu)} ({time.time() - t0:.0f} s)", flush=True)
    J3 = torch.stack(cols, 1).double()
    G3 = (J3.T @ J3).numpy()
    del J3
    # joint Gram over [inputs q, E331 nuisances, E300 nuisances, shared nuisances]
    z = np.load(REPO / a.e331_gram, allow_pickle=True)
    G1, n_g1 = z["G"], [str(x) for x in z["names"]]
    assert n_g1[:n1] == qn[:n1], "E331 Gram inputs differ from the joint coordinates"
    nu1 = [("shared:" if x.split("[")[0] in ("dtr", "blur_u") else "E331:") + x for x in n_g1[n1:]]
    allnames = list(qn) + [x for x in nu1 if not x.startswith("shared:")] + [x for x in nu if not x.startswith("shared:")] \
        + sorted(set(x for x in nu1 + nu if x.startswith("shared:")))
    ix = {k: i for i, k in enumerate(allnames)}
    G = np.zeros((len(allnames), len(allnames)))
    i1 = [ix[k] for k in list(qn[:n1]) + nu1]
    G[np.ix_(i1, i1)] += G1
    i3 = [ix[k] for k in names + nu]
    G[np.ix_(i3, i3)] += G3
    n = len(qn)
    Gii, Gin, Gnn = G[:n, :n], G[:n, n:], G[n:, n:]
    S = Gii - Gin @ np.linalg.pinv(Gnn, rcond=1e-10) @ Gin.T
    res = {"fit": a.fit, "e331_fit": a.e331_fit, "e331_gram": a.e331_gram, "eps": a.eps, "names": list(qn),
           "nuisances": allnames[n:], "n_rows_e300": B, "n_px_e300": int(base.numel())}
    for key, M in (("marginal", S), ("plain", Gii)):
        w, V = np.linalg.eigh((M + M.T) / 2)
        o = np.argsort(w)[::-1]
        w, V = np.clip(w[o], 0, None), V[:, o]
        s = np.sqrt(w)
        res[key] = {"singular_values": s.tolist(), "relative": (s / s[0]).tolist()}
        for cut in a.cut:
            k = int((s >= cut * s[0]).sum())
            lev = np.sqrt(((V[:, :k] * s[:k]) ** 2).sum(1))
            res[key][f"cut{cut:g}"] = {"k": k, "leverage": dict(zip(qn, (lev / lev.max()).tolist()))}
            if key == "marginal" and not a.smoke:
                (OUT / f"subspace_{a.tag}_cut{cut:g}.json").write_text(json.dumps(
                    {"names": list(qn), "directions": V[:, :k].tolist(), "singular_values": s[:k].tolist(), "cut": cut,
                     "source": a.tag}, indent=1))
    # E331 alone in the same coordinates (its rows of G only), for comparison
    G1e = np.zeros_like(G)
    G1e[np.ix_(i1, i1)] += G1
    S1 = G1e[:n, :n] - G1e[:n, n:] @ np.linalg.pinv(G1e[n:, n:], rcond=1e-10) @ G1e[n:, :n]
    s1 = np.sqrt(np.clip(np.sort(np.linalg.eigvalsh((S1 + S1.T) / 2))[::-1], 0, None))
    res["e331_only_singular_values"] = s1.tolist()
    res["e331_only_relative_to_joint_top"] = (s1 / res["marginal"]["singular_values"][0]).tolist()
    if a.smoke:
        print("smoke: inputs", names, "E300 nuisances", nu, "joint G", G.shape, "k(5 %)", res["marginal"]["cut0.05"]["k"])
        return
    np.savez(OUT / f"{a.tag}_gram.npz", G=G, names=np.array(allnames))
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    r = res["marginal"]
    print("marginal: relative singular values " + " ".join(f"{x:.3f}" for x in r["relative"][:20]), flush=True)
    for cut in a.cut:
        lev = r[f"cut{cut:g}"]["leverage"]
        top = sorted(lev.items(), key=lambda kv: -kv[1])[:12]
        print(f"  cut {cut:g}: k = {r[f'cut{cut:g}']['k']}; leverage " + ", ".join(f"{k} {v:.2f}" for k, v in top), flush=True)
    print(f"-> {OUT / (a.tag + '.json')} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
