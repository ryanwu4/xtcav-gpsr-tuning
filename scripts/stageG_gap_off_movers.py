"""Could the sextupole movers take the model's bend of x over the energy rows onto the measured one? A diagnostic on the
fit's own model, TCAV off, no row correction; no fit is run and no state is changed.

At rows with a measured TCAV-off image (as stageG_gap_off.py): the x-centre curve of the surrogate's image at the
fitted state, the same with each of the eight mover offsets moved by +-STEP (their effect), and the measured curve.
Then a damped least-squares search over the four x movers only (one set of mover values for the day, each row's
constant offset removed, at most 100 um per mover per iteration, inside the surrogate's range), the model
re-evaluated at every iteration: how close the model's curves can come to the measured ones by movers alone.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_off_movers.py PROBE [N_ROWS] [N_ITER]
-> results/stageG/gap/off_movers_<probe>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402
from stageG_gap_off import E331_MATCHED, MATCH_TOL_DEG, NONE, PX_UM, curve, measured_off, raw_off  # noqa: E402

MOVERS = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset", "S1ER_xOffset", "S1ER_yOffset"]
STEP_M = 100e-6


def centred(d, w):
    ok = np.isfinite(d)
    return d - (w[ok] * d[ok]).sum() / w[ok].sum()


@torch.no_grad()
def main():
    name = sys.argv[1]
    nrows = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    niter = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    fit = json.loads((REPO / pt["fit"]).read_text())
    pr = min(fit["fits"], key=lambda q: q["final_img_loss"])["per_run"]
    pivot = {k.split("/")[1]: v.get("pivot_scan_deg", 0.0) for k, v in pr.items()}
    e331 = m.session == "E331"
    meas = {r: measured_off(r) for r in (("16035",) if e331 else ("15668", "15671", "15673")) if (REPO / NONE[r]).exists()}
    keys = list(m.s.norm["knob_keys"])
    lo, hi = (np.array(m.s.norm[k], float) for k in ("knob_low", "knob_high"))
    jm = [keys.index(k) for k in MOVERS]
    cand = []
    for r in probe["rows"]:
        if r["point"] != "fit":
            continue
        if e331 and r["run"] in E331_MATCHED and "16035" in meas:
            im35, sc35 = meas["16035"]
            dist = r["scan_deg"] - pivot[r["run"]]
            s = min(im35, key=lambda q: abs((sc35[q] - pivot["16035"]) - dist))
            if abs((sc35[s] - pivot["16035"]) - dist) <= MATCH_TOL_DEG:
                cand.append((r, im35[s]))
        elif not e331 and r["run"] in meas and int(r["step"]) in meas[r["run"]][0]:
            cand.append((r, meas[r["run"]][0][int(r["step"])]))
    cand = [cand[int(round(q))] for q in np.linspace(0, len(cand) - 1, min(nrows, len(cand)))]

    def model_curve(i, delta_m):
        k = m.knobs()[[i]].clone()
        for j, dm in zip(jm, delta_m):
            k[0, j] = k[0, j] + dm / (hi[j] - lo[j])
        inside = bool(((k[0, jm] >= 0) & (k[0, jm] <= 1)).all())
        beam, qd, qw = m._beam(k.clamp(0, 1), [i])
        d, w, st = curve(raw_off(m, beam, qd, qw))
        return d, w, st, inside

    now = np.array([float(lo[j] + float(m.knobs()[0, j]) * (hi[j] - lo[j])) for j in jm])
    meas_c = [curve(im) for _, im in cand]
    idx = [pos[(r["run"], r["step"])] for r, _ in cand]

    def assemble(delta, active):
        """residual (measured - model) and the model's response to the active movers at mover changes delta [m]."""
        A, b, W, bend, shear = [], [], [], [], []
        for (dm_, wm_, _), i in zip(meas_c, idx):
            d0, w0, st0, _ = model_curve(i, delta)
            J = np.full((len(d0), len(active)), np.nan)
            for c, q in enumerate(active):
                e = np.zeros(8)
                e[q] = STEP_M
                dp, wp, _, _ = model_curve(i, delta + e)
                dn, wn, _, _ = model_curve(i, delta - e)
                ok = np.isfinite(dp) & np.isfinite(dn)
                J[ok, c] = (centred(dp, wp) - centred(dn, wn))[ok] / 2.0
            ok = np.isfinite(dm_) & np.isfinite(d0) & np.isfinite(J).all(1)
            w = np.minimum(wm_, w0)[ok]
            w = w / w.sum()
            res = (centred(dm_, wm_) - centred(d0, w0))[ok]
            A.append(J[ok] - (w[:, None] * J[ok]).sum(0)), b.append(res - (w * res).sum()), W.append(w / len(idx))
            bend.append(st0["bend_rms"]), shear.append(st0["shear"])
        return np.concatenate(A), np.concatenate(b), np.concatenate(W), float(np.median(bend)), float(np.median(shear))

    rms = lambda W, v: float(np.sqrt((W * v ** 2).sum()) * PX_UM)
    A, b, W, bend0, shear0 = assemble(np.zeros(8), list(range(8)))
    mb, ms = float(np.median([c[2]["bend_rms"] for c in meas_c])), float(np.median([c[2]["shear"] for c in meas_c]))
    print(f"== {name}: {len(cand)} rows with a measured TCAV-off image; mover step {STEP_M * 1e6:.0f} um; surrogate's mover range +-{hi[jm[0]] * 1e6:.0f} um")
    print("   effect of each mover on the model's x-centre curve, rms over the rows, screen um per 100 um: " +
          "  ".join(f"{k.replace('_', ' ').replace('Offset', '')} {rms(W, A[:, q]):.0f}" for q, k in enumerate(MOVERS)))
    print(f"   measured: bend rms {mb:.1f}, shear {ms:+.1f} screen um")
    active = [q for q, k in enumerate(MOVERS) if "_x" in k]
    delta = np.zeros(8)
    hist = []
    for it in range(niter + 1):
        if it:
            A, b, W, bend0, shear0 = assemble(delta, active)
        else:
            A = A[:, active]
        hist.append({"iteration": it, "movers_um": ((now + delta) * 1e6).tolist(), "curve_rms": rms(W, b), "bend_rms": bend0, "shear": shear0})
        print(f"   iteration {it}: x movers [um] " + " ".join(f"{(now + delta)[q] * 1e6:+.0f}" for q in active) +
              f" | model against measured curves {rms(W, b):.1f} | model bend rms {bend0:.1f}, shear {shear0:+.1f}", flush=True)
        if it == niter:
            break
        sw = np.sqrt(W)[:, None]
        Aw, bw = A * sw, b * sw[:, 0]
        s = np.linalg.solve(Aw.T @ Aw + 1e-2 * np.trace(Aw.T @ Aw) / len(active) * np.eye(len(active)), Aw.T @ bw)
        s = s / max(1.0, np.abs(s).max())                                   # at most one STEP per mover per iteration
        delta[active] += s * STEP_M
        delta = np.clip(now + delta, lo[jm], hi[jm]) - now
    (REPO / "results/stageG/gap" / f"off_movers_{name}.json").write_text(json.dumps({"movers": MOVERS, "measured_bend_rms": mb, "measured_shear": ms, "history": hist}))


if __name__ == "__main__":
    main()
