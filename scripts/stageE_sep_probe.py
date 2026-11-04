"""Stage E feasibility probe (Ryan 11-03): can any state inside the CNF box reproduce the MEASURED E331
drive-witness separations? Fits the E331 ForwardModel parameters to the per-step separation only (no
images, no rendering).

Separation = the measured feature's definition (twobunch_s2e_rl.xtcav_metrics.energy_gated_image_features,
mean version): split the streaked image in energy at the minimum of the smoothed energy projection
between its two most prominent peaks, separation = |difference of the two bands' charge-weighted mean
time coordinate| in bunch um (screen x / 14.19). Model side: the same split on the tracked particles'
energy coordinate (projection smoothed by 2 px plus the fitted energy blur, split detached), band means
over particles (differentiable in x). Measured side: per step, the mean over shots of eg_sep_mean_um
from features_rowref2.npz (the fit targets' row convention).

Arms (--arm):
  phys   L2 shift held at the BC14 anchor (0) and L2 gain held at 1 (the audit's PHAS/PDES slopes
         0.95-1.11); L1 session offset + per-run L1 shifts, delay and all CNF knobs free in the box
  loose  also the per-run L2 shift and gain free, with the image fit's priors
Weak priors as in the image fit (lambda_reach on the knob ridge and the nuisances).
Init (--init): 'baseline' (zero deltas) or a fit JSON (its best restart's state).

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageE_sep_probe.py --arm phys --init baseline --tag phys_base
-> results/stageE/sep_probe/<tag>.json, <tag>.png
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage, signal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402
import run_stageD3_fit as D3  # noqa: E402
from stageD3_step_select import per_step  # noqa: E402
from xtcav_gpsr_tuning.screen import PIXEL_UM  # noqa: E402

S2R = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results")
CAL_SCALED = 14.19          # um on screen per um of bunch (E331 logbook), as the measured feature
SMOOTH_PX = 2.0             # the measured feature's projection smoothing
REL_TOL, ABS_TOL_UM = 0.10, 10.0
OUT = E.OUT / "sep_probe"


def measured(runs):
    """{run: (mean eg_sep_mean_um per 0-based step, n shots, sign)}."""
    out = {}
    for r in runs:
        mc = json.loads(Path(E.MC.format(r["dataset"])).read_text())
        n = len(mc["L2_scan_vals_deg"])
        s = {"+90": 1.0, "-90": -1.0}[mc["xtcav_sign"]]
        F = np.load(S2R / "tier0_real_features" / r["dataset"] / "features_rowref2.npz")
        mean = np.array([np.nanmean(F["eg_sep_mean_um"][(F["step"] == i + 1) & (F["streak_sign"] == s)])
                         if np.isfinite(F["eg_sep_mean_um"][(F["step"] == i + 1) & (F["streak_sign"] == s)]).any()
                         else np.nan for i in range(n)])
        med = per_step(F["eg_sep_median_um"], F["step"], F["streak_sign"], n, s)[0]
        out[r["run"]] = {"mean": mean, "median": med, "scan": np.asarray(mc["L2_scan_vals_deg"])}
    return out


def split_value(y_px, q, smooth_px):
    """Energy split [px] at the minimum of the smoothed projection between its two most prominent
    peaks (numpy, detached); None if fewer than two peaks."""
    lo, hi = np.floor(y_px.min()) - 10, np.ceil(y_px.max()) + 10
    edges = np.arange(lo, hi + 1.0)
    h, _ = np.histogram(y_px, bins=edges, weights=q)
    h = ndimage.gaussian_filter(h, sigma=smooth_px)
    pks, _ = signal.find_peaks(h)
    if len(pks) < 2:
        return None
    prom = signal.peak_prominences(h, pks)[0]
    a, b = np.sort(pks[np.argsort(prom)[::-1][:2]])
    k = a + int(np.argmin(h[a:b + 1]))
    return float(edges[k] + 0.5)


def model_sep(m, rows, sign):
    """Per row: energy-gated separation [bunch um] (differentiable, NaN if no split), the tagged
    drive-witness centroid separation [bunch um], and whether the split worked."""
    beam, qd, qw = m._beam(m.knobs()[rows], rows)
    o = m._track(beam, sign, m.phi * 360.0)
    px = PIXEL_UM * 1e-6
    z = o.x / px * PIXEL_UM / CAL_SCALED                    # bunch um
    y = o.y / px * torch.exp(m.log_nu_y)                     # energy axis [px]
    q = torch.cat([qd, qw], 1)
    blur = float(m.blur_sigma_px()[0, 0]) if m.fit_blur else 0.0
    sm = float(np.hypot(SMOOTH_PX, blur))
    eg, tag, ok = [], [], []
    nd = m.n
    for j in range(len(rows)):
        yj, qj = y[j].detach().cpu().numpy(), q[j].detach().cpu().numpy()
        ys = split_value(yj, qj, sm)
        zd = (z[j, :nd] * qd[j]).sum() / qd[j].sum()
        zw = (z[j, nd:] * qw[j]).sum() / qw[j].sum()
        tag.append((zw - zd).abs())
        if ys is None:
            eg.append(tag[-1]), ok.append(False)        # no split: fall back to the tagged separation
            continue
        lo = torch.as_tensor(yj < ys, device=z.device)
        ql, qh = q[j] * lo, q[j] * (~lo)
        if float(ql.sum()) <= 0 or float(qh.sum()) <= 0:
            eg.append(tag[-1]), ok.append(False)
            continue
        eg.append(((z[j] * qh).sum() / qh.sum() - (z[j] * ql).sum() / ql.sum()).abs()), ok.append(True)
    return torch.stack(eg), torch.stack(tag), ok


def target_sign(t, i):
    return 1.0 if float(t["images"][0, i].sum()) > 0 else -1.0


def run_rows(m, t, meta, chunk, fn):
    """Apply fn(rows, sign) over the streaked rows grouped by TCAV sign, in chunks."""
    idx = [i for i, q in enumerate(meta) if q["run"] != "16035"]
    for s in (1.0, -1.0):
        sel = [i for i in idx if target_sign(t, i) == s]
        for lo in range(0, len(sel), chunk):
            fn(sel[lo:lo + chunk], s)


def priors(m, cfg_d2, arm):
    lam = float(cfg_d2["lambda_reach"])
    l = ((m.delta_norm / m.s.sigma_norm) ** 2).sum()
    l = l + ((m.l1_shift_deg / D3.L1_SIGMA_DEG) ** 2).sum() + (m.l1_session_deg / m.l1_session_sigma) ** 2
    if arm == "loose":
        l = l + ((m.l2_shift_deg / D3.L2_SIGMA_DEG) ** 2).sum() + ((m.l2_gain_m1 / m.l2_gain_sigma) ** 2).sum()
    return lam * l


def evaluate(m, t, meta, meas, chunk):
    out = []
    with torch.no_grad():
        def f(rows, s):
            eg, tag, ok = model_sep(m, rows, s)
            for k, i in enumerate(rows):
                q = meta[i]
                out.append({"run": q["run"], "step": q["step"], "scan_deg": q["scan_deg"], "sign": s,
                            "model_eg_um": float(eg[k]), "model_tagged_um": float(tag[k]), "split_ok": ok[k],
                            "meas_mean_um": float(meas[q["run"]]["mean"][q["step"]]),
                            "meas_median_um": float(meas[q["run"]]["median"][q["step"]])})
        run_rows(m, t, meta, chunk, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["phys", "loose"], required=True)
    ap.add_argument("--init", default="baseline")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--n-particles", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--full-stride", type=int, default=2)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--freeze", nargs="*", default=[], help="fit knobs held at their start value (e.g. distgen:total_charge:value)")
    ap.add_argument("--l1-session", type=float, default=None, help="hold the E331 L1 session offset at this value [deg]")
    args = ap.parse_args()
    E.MODEL, E.BEAM_FRAME, E.N_PARTICLES = "cnf_wide2", True, args.n_particles
    torch.manual_seed(0)
    _, cfg_d2, models, tgts, metas, runs_of = E.make_models(["E331"], "A", "win", args.device, seed=0)
    m, t, meta, runs = models[0], tgts[0], metas[0], runs_of[0]
    init_state = None
    if args.init != "baseline":
        fit = json.loads(Path(args.init).read_text())
        init_state = min(fit["fits"], key=lambda q: q["final_img_loss"])["state"]
        E.load_state(models, init_state)
    if args.arm == "phys":
        with torch.no_grad():
            m.l2_shift_deg.zero_(), m.l2_gain_m1.zero_()
        m.l2_shift_deg.requires_grad_(False), m.l2_gain_m1.requires_grad_(False)
    for name in ("log_nu_y", "dtr", "blur_u", "log_sdelta", "log_ex"):        # imaging terms: not seen here
        p = getattr(m, name, None)
        if isinstance(p, torch.nn.Parameter):
            p.requires_grad_(False)
    if args.freeze:                                # zero gradient -> Adam leaves these entries of delta_raw unchanged
        hold = torch.tensor([k not in args.freeze for k in m.s.fit_knobs], dtype=m.delta_raw.dtype)
        assert int((hold == 0).sum()) == len(args.freeze), args.freeze
        m.delta_raw.register_hook(lambda g: g * hold)
    if args.l1_session is not None:
        with torch.no_grad():
            m.l1_session_deg.fill_(args.l1_session)
        m.l1_session_deg.requires_grad_(False)
    meas = measured([r for r in runs if r["run"] != "16035"])
    ev0 = evaluate(m, t, meta, meas, args.chunk)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * 0.05)
    n_rows = sum(1 for q in meta if q["run"] != "16035")
    hist, t0 = [], time.time()
    for it in range(args.iters):
        opt.zero_grad()
        tot = [0.0]

        def f(rows, s):
            eg, _, _ = model_sep(m, rows, s)
            r = torch.tensor([meas[meta[i]["run"]]["mean"][meta[i]["step"]] for i in rows], dtype=eg.dtype)
            ok = torch.isfinite(r)
            res = ((eg - r.nan_to_num(0.0)) / (REL_TOL * r.nan_to_num(0.0) + ABS_TOL_UM)) ** 2
            l = (res * ok).sum() / n_rows
            l.backward()
            tot[0] += float(l.detach())
        run_rows(m, t, meta, args.chunk, f)
        pen = priors(m, cfg_d2, args.arm)
        pen.backward()
        opt.step(), sched.step()
        hist.append(tot[0] + float(pen.detach()))
        if it % 10 == 0 or it == args.iters - 1:
            print(f"iter {it}: loss {hist[-1]:.4f} (data {tot[0]:.4f}) L1 session {float(m.l1_session_deg):+.2f} deg "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    ev1 = evaluate(m, t, meta, meas, args.chunk)
    st = E.state(models)
    # full scans at the fitted state (stride), for the minimum position
    _, _, mf, tf, metf, _ = E.make_models(["E331"], "A", "full", args.device, seed=0)
    E.load_state(mf, st)
    if args.arm == "phys":
        with torch.no_grad():
            mf[0].l2_shift_deg.zero_(), mf[0].l2_gain_m1.zero_()
    keep = [i for i, q in enumerate(metf[0]) if q["step"] % args.full_stride == 0]
    sub_meta = [metf[0][i] for i in keep]
    mf0 = mf[0]
    full = []
    with torch.no_grad():
        for s in (1.0, -1.0):
            sel = [i for i in keep if metf[0][i]["run"] != "16035" and target_sign(tf[0], i) == s]
            for lo in range(0, len(sel), args.chunk):
                rows = sel[lo:lo + args.chunk]
                eg, tag, ok = model_sep(mf0, rows, s)
                for k, i in enumerate(rows):
                    q = metf[0][i]
                    full.append({"run": q["run"], "step": q["step"], "scan_deg": q["scan_deg"],
                                 "model_eg_um": float(eg[k]), "model_tagged_um": float(tag[k]), "split_ok": ok[k],
                                 "meas_mean_um": float(meas[q["run"]]["mean"][q["step"]])})
    del sub_meta
    summary = E.summary(models, runs_of, metas)
    res = {"tag": args.tag, "arm": args.arm, "init": args.init, "freeze": args.freeze, "l1_session_fixed": args.l1_session, "iters": args.iters,
           "n_particles": args.n_particles,
           "rel_tol": REL_TOL, "abs_tol_um": ABS_TOL_UM, "hist": hist, "minutes": (time.time() - t0) / 60,
           "eval_init": ev0, "eval_fit": ev1, "full": full, "state": st, **summary}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps(res, indent=1))
    # per-run report
    for run in [r["run"] for r in runs if r["run"] != "16035"]:
        a = [e for e in ev1 if e["run"] == run]
        b = [e for e in ev0 if e["run"] == run]
        rat = np.array([e["model_eg_um"] / e["meas_mean_um"] for e in a])
        rat0 = np.array([e["model_eg_um"] / e["meas_mean_um"] for e in b])
        p = summary["per_run"][f"E331/{run}"]
        print(f"{run}: model/measured separation median {np.nanmedian(rat):.2f} (init {np.nanmedian(rat0):.2f}); "
              f"split ok {np.mean([e['split_ok'] for e in a]) * 100:.0f} %; L1 {p['l1_deg']:+.2f} deg, "
              f"L2 at pivot {p['l2_at_pivot_deg']:+.2f}, gain {p['l2_gain']:.2f}", flush=True)
    big = {k: round(v, 2) for k, v in summary["pulls"]["E331"].items() if abs(v) > 1.5}
    print("pulls > 1.5:", big, flush=True)
    # figure: separation vs scan per run
    rl = [r["run"] for r in runs if r["run"] != "16035"]
    fig, ax = plt.subplots(3, 4, figsize=(18, 10.5))
    for a_, run in zip(ax.flat, rl):
        mm = meas[run]
        a_.plot(mm["scan"], mm["mean"], "k.", ms=4, label="measured")
        fr = sorted((e for e in full if e["run"] == run), key=lambda e: e["scan_deg"])
        a_.plot([e["scan_deg"] for e in fr], [e["model_eg_um"] for e in fr], "-", color="#2a6fdb", label="model (fitted)")
        a_.plot([e["scan_deg"] for e in fr], [e["model_tagged_um"] for e in fr], ":", color="#2a6fdb", lw=1,
                label="model, tagged centroids")
        b = sorted((e for e in ev0 if e["run"] == run), key=lambda e: e["scan_deg"])
        a_.plot([e["scan_deg"] for e in b], [e["model_eg_um"] for e in b], "x", color="#999999", ms=4, label="model (init)")
        w = next(r for r in runs if r["run"] == run)["window"]
        for s in w:
            a_.axvspan(mm["scan"][s] - 0.125, mm["scan"][s] + 0.125, color="#d9efdf", lw=0)
        a_.set_title(run, fontsize=9)
        a_.set_ylim(0, max(600, np.nanmax(mm["mean"]) * 1.3))
    ax.flat[0].legend(fontsize=7)
    fig.supxlabel("L2 scan value [deg]"), fig.supylabel("drive-witness separation [bunch um]")
    fig.suptitle(f"Stage E separation probe {args.tag} ({args.arm}, init {Path(args.init).stem})")
    fig.tight_layout()
    fig.savefig(OUT / f"{args.tag}.png", dpi=100)


if __name__ == "__main__":
    main()
