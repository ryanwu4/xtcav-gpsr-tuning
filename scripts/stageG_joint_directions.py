"""Principal directions of a joint E300 + E331 fit with shared machine inputs (variant A) at its fitted state, and the
start state of the fit restricted to them (Ryan 11-26: "Can we also do the principal directions fits afterwards for
E300/E331/joint?").

Each day's sensitivity is scripts/stageG_e331_jacobian.py run at that day's half of the joint fit
(scripts/stageG_extract_session.py, --state fitted), with that day's nuisances marginalized (Schur complement of its
Gram). The joint information is the sum of the two days' Schur complements in the joint coordinates of
run_stageE_fit.subspace_pulls: the E331 model's inputs and final-focus settings, the common inputs in their shared
prior widths, then E300's own inputs and final-focus settings as "E300:<name>". A nuisance that the joint fit shares
between the days (spectrometer quad tweaks, image blur) is marginalized for each day separately here, which leaves the
nuisances a little more freedom than the joint fit gives them (so the directions are, if anything, conservative).
Directions: eigenvectors with singular value >= CUT x the largest. Start state: the joint fit's state with its joint
input pulls projected onto the directions, everything else (phases, gains, streak, blur, ...) as fitted.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src \\
    python scripts/stageG_joint_directions.py results/stageE/fits/<JOINT>.json \\
      --e300 E300_from_<JOINT>_fitted --e331 E331_from_<JOINT>_fitted [--cut 0.05] [--device cuda] [--no-eval]
  (--e300 / --e331: tags of the two sensitivities, results/stageG/identifiability/<tag>.json and <tag>_gram.npz)
-> results/stageG/identifiability/subspace_<JOINT>_fitted_cut<CUT>.json   (run_stageE_fit.py --subspace FILE WEIGHT)
   results/stageE/fits/<JOINT>_dir<NN>_start_E300.json, ..._start_E331.json (run_stageE_fit.py --init-state, in order)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
ID = REPO / "results" / "stageG" / "identifiability"
FITS = REPO / "results" / "stageE" / "fits"


def day_schur(tag):
    """(input names, Schur complement of the inputs with the nuisances marginalized) of one day's sensitivity"""
    names = json.loads((ID / f"{tag}.json").read_text())["names"]
    z = np.load(ID / f"{tag}_gram.npz")
    assert list(z["names"][:len(names)]) == names, f"{tag}: Gram and names differ"
    G, n = z["G"], len(names)
    S = G[:n, :n] - G[:n, n:] @ np.linalg.pinv(G[n:, n:], rcond=1e-10) @ G[:n, n:].T
    return names, (S + S.T) / 2


@torch.no_grad()
def main():
    import run_stageE_fit as F
    from stageG_e331_jacobian import set_ff_pull
    from stageG_joint_jacobian import set_pull          # a day's own input: its delta_sess_raw; a common one: delta_raw

    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--e300", required=True)
    ap.add_argument("--e331", required=True)
    ap.add_argument("--cut", type=float, default=0.05)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-eval", action="store_true", help="skip the image losses (no forward pass; a CPU check)")
    ap.add_argument("--out-tag", default=None, help="name the outputs after this tag instead of the joint fit's")
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    assert d["sessions"] == ["E300", "E331"] and d["variant"] == "A", "a shared-state joint fit of E300 and E331"
    J = a.out_tag or d["tag"]
    F.configure_from_fit(d)
    cfg, _, models, tgts, _, _ = F.make_models(["E300", "E331"], "A", "win", a.device)
    m3, m1 = models
    F.load_state(models, min(d["fits"], key=lambda q: q["final_img_loss"])["state"])
    assert m3.delta_raw is m1.delta_raw, "variant A shares delta_raw"
    qn, q = F.subspace_pulls(models)
    qn, q = list(qn), q.detach().cpu().numpy().astype(float)
    idx = {k: i for i, k in enumerate(qn)}

    S = np.zeros((len(qn), len(qn)))
    for mdl, tag in ((m1, a.e331), (m3, a.e300)):
        names, Sd = day_schur(tag)
        assert names == list(F.input_pulls(mdl)[0]), f"{tag}: inputs differ from the joint fit's {mdl.session} model"
        if mdl is m1:
            P = [idx[k] for k in names]
        else:                                            # E300: its own inputs in the E300 block, common ones shared
            P = [idx[f"E300:{k}"] if f"E300:{k}" in idx else idx[k] for k in names]
        assert len(set(P)) == len(P)
        S[np.ix_(P, P)] += Sd
        print(f"{mdl.session}: {tag}, {len(names)} inputs mapped into {len(qn)} joint coordinates")
    w, V = np.linalg.eigh(S)
    o = np.argsort(w)[::-1]
    w, V = np.clip(w[o], 0, None), V[:, o]
    s = np.sqrt(w)
    k = int((s >= a.cut * s[0]).sum())
    Vk = V[:, :k]
    lev = np.sqrt(((Vk * s[:k]) ** 2).sum(1))
    lev = lev / lev.max()
    print("relative singular values " + " ".join(f"{x:.3f}" for x in (s / s[0])[:18]))
    print(f"cut {a.cut:g}: k = {k}; leverage " + ", ".join(f"{qn[i]} {lev[i]:.2f}" for i in np.argsort(-lev)[:14]))
    nn = f"{int(round(a.cut * 100)):02d}"
    sub = ID / f"subspace_{J}_fitted_cut{a.cut:g}.json"
    sub.write_text(json.dumps({"names": qn, "directions": Vk.tolist(), "singular_values": s[:k].tolist(), "cut": a.cut,
                               "source": f"{d['tag']} fitted: {a.e300} + {a.e331}"}, indent=1))

    qp = Vk @ (Vk.T @ q)
    print(f"joint input pulls: |pulls| {np.linalg.norm(q):.2f}, outside the {k} directions {np.linalg.norm(q - qp):.2f}; "
          f"projected |pulls| {np.linalg.norm(qp):.2f}")

    def img():
        e = F.evaluate(models, tgts, cfg)
        n = [2 * m.base.shape[0] for m in models]
        return sum(x["img"] * c for x, c in zip(e, n)) / sum(n), [x["img"] for x in e]

    if not a.no_eval:
        tot, per = img()
        print(f"image loss as fitted {tot:.4f} (E300 {per[0]:.4f}, E331 {per[1]:.4f})")
    for i, name in enumerate(qn):
        mdl, key = (m3, name[5:]) if name.startswith("E300:") else (m1, name)
        j = list(F.input_pulls(mdl)[0]).index(key)
        nc = len(mdl.s.fit_knobs)
        if j < nc:
            set_pull(mdl, j, qp[i])
        else:
            set_ff_pull(mdl, j - nc, qp[i])
    got = F.subspace_pulls(models)[1].detach().cpu().numpy()
    assert np.abs(got - qp).max() < 2e-3, np.abs(got - qp).max()
    if not a.no_eval:
        tot, per = img()
        print(f"image loss with the pulls projected {tot:.4f} (E300 {per[0]:.4f}, E331 {per[1]:.4f})")
    for ses, st in zip(("E300", "E331"), F.state(models)):
        out = FITS / f"{J}_dir{nn}_start_{ses}.json"
        out.write_text(json.dumps({"source_fit": a.fit, "subspace": str(sub.relative_to(REPO)),
                                   "note": "stageG_joint_directions.py: joint input pulls projected onto the directions",
                                   "state": [st]}))
        print("->", out.relative_to(REPO))
    print("->", sub.relative_to(REPO))


if __name__ == "__main__":
    main()
