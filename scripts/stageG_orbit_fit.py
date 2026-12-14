"""State fit with the final-focus orbit (docs/stageG_twoday_orbit_plan.md; Ryan 12-06: steer the FF correctors to the
measured orbit, one offset per BPM and axis shared by the days). run_stageE_fit.py with:

1. Orbit term. Per fitted row, the model's charge-weighted centroid (TCAV off) at M5FF / M0EX / M1EX / M2EX
   (BPMs 3156 / 3218 / 3265 / 3315), from the same beam the image loss of that chunk uses, against the step's TCAV-off
   BPM medians (results/stageG/ff_orbit/orbit_<day>.json, picked by the session's selection file). Residual =
   measured - model - c, c = 8 BPM offsets (x, y per BPM) shared by every session, a parameter of the first model
   (not in the saved state). Loss += W [sum (r / sigma_n)^2 + sum (c / sigma_c)^2].
2. Pre-steer before every restart: the corrector settings of each session and c by linear least squares on that
   loss (the MFFF beam does not depend on the correctors; their response by finite difference), correctors kept
   inside 0.95 of their hard bound, then c refitted.
3. --random-start: every restart that does not load --init-state starts with the 8 sextupole offsets uniform in the
   +-2 mm box (within each one's bound) and every other machine input and FF setting drawn from its prior
   (Ryan 12-06); nuisances (block L1 / L2, gains, blur, streak) as run_stageE_fit sets them. With --variant A
   (inputs shared between sessions except --session-knobs) a shared input takes the last session's draw.
4. --gpsr SESSION: the DTOTR1 GPSR quad-scan images (results/stageG/doc1205/gpsr/gpsr_term.py) on that session's
   model (Ryan 12-06: the GPSR runs share the evening state). --gpsr-anchor (Ryan 12-06): each run at its recorded
   L1 / L2 relative to the base row's step record, plus one shared offset (--gpsr-off-sigma, deg) and one linear drift
   (--gpsr-drift-sigma, deg/h) per linac. --gpsr-per-dipole (Ryan 12-06 16:00): one DTOTR1 energy scale and streak
   factor per dipole setting (10 GeV, 2.5 GeV runs).

The orbit and GPSR results go into each restart's entry of the fit JSON ("orbit", "gpsr").

5. --orbit-axes x (Ryan 12-07, test (c1)): only the x channels enter the orbit loss and the pre-steer; the y channels
   are still recorded per row ("mask_all") and their residual printed, unfitted (their offsets c stay at 0).

  stageG_orbit_fit.py [--orbit-w 1e-3] [--orbit-sigma-um 50] [--offset-sigma-mm 0.15] [--orbit-axes xy] [--no-presteer]
      [--random-start] [--q6e -145] [--gpsr SESSION [--gpsr-w 1] [--gpsr-runs R,..] [--gpsr-iso-blur]
      [--gpsr-dl2 0] [--gpsr-lam 0.01] [--gpsr-anchor [--gpsr-off-sigma 1] [--gpsr-drift-sigma 1]] [--gpsr-per-dipole] [--gpsr-nu0 C]]
      ++ <run_stageE_fit.py args>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "results/stageG/doc1205/gpsr"))
import cheetah  # noqa: E402
import run_stageE_fit as R  # noqa: E402

BPMS = (("3156", "M5FF"), ("3218", "M0EX"), ("3265", "M1EX"), ("3315", "M2EX"))
CH = [f"{a}{b}" for b, _ in BPMS for a in "xy"]
OFFSETS = [f"{s}_{a}Offset" for s in ("S1EL", "S2EL", "S2ER", "S1ER") for a in "xy"]
BOX_M = 2e-3

argv = sys.argv[1:]
cut = argv.index("++")
mine, rest = argv[:cut], argv[cut + 1:]
opt = {"--orbit-w": "1e-3", "--orbit-sigma-um": "50", "--offset-sigma-mm": "0.15", "--q6e": "-145.0", "--orbit-axes": "xy",
       "--gpsr": None, "--gpsr-w": "1.0", "--gpsr-runs": "E331_20478,E331_20479,E331_20474,E331_20475",
       "--gpsr-dl2": "0.0", "--gpsr-lam": "0.01", "--gpsr-off-sigma": "1.0", "--gpsr-drift-sigma": "1.0",
       "--gpsr-nu0": None}
flags = set()
i = 0
while i < len(mine):
    if mine[i] in ("--no-presteer", "--random-start", "--gpsr-iso-blur", "--gpsr-anchor", "--gpsr-per-dipole"):
        flags.add(mine[i]); i += 1
    else:
        assert mine[i] in opt, f"unknown option {mine[i]}"
        opt[mine[i]] = mine[i + 1]; i += 2
W, SIG_N, SIG_C = float(opt["--orbit-w"]), float(opt["--orbit-sigma-um"]) * 1e-6, float(opt["--offset-sigma-mm"]) * 1e-3
AXES = opt["--orbit-axes"]
assert AXES in ("xy", "x", "y"), AXES
SEED0 = int(rest[rest.index("--seed0") + 1]) if "--seed0" in rest else 0
INIT = "--init-state" in rest
for s in rest[rest.index("--sessions") + 1:]:
    if s.startswith("--"):
        break
    R.Q6E_KG[s] = float(opt["--q6e"])
TERM = None
if opt["--gpsr"]:
    import gpsr_term as G
    TERM = G.GPSRTerm(opt["--gpsr-runs"].split(","), w=float(opt["--gpsr-w"]), lam_g=float(opt["--gpsr-lam"]),
                      dl2_mu=float(opt["--gpsr-dl2"]), iso_blur="--gpsr-iso-blur" in flags,
                      anchor="--gpsr-anchor" in flags, off_sigma=float(opt["--gpsr-off-sigma"]),
                      drift_sigma=float(opt["--gpsr-drift-sigma"]), per_dipole="--gpsr-per-dipole" in flags,
                      nu0=float(opt["--gpsr-nu0"]) if opt["--gpsr-nu0"]   # --gpsr-nu0: DTOTR1 energy-axis prior centre
                      else 54.9 / 55.92 if "--no-dtotr2-drift" in rest else G.NU0)   # segment eta 55.92 mm without the drift
MODELS = []                             # the current restart's models (make_models)
STATE = {"calls": 0, "chi": {}}


# ----------------------------------------------------------------------------- set-up
def session_sel(sname):
    return R.D1203_SEL if sname == "D1203" else R.DEPLOY_CFG[sname]["sel"]


def orbit_rows(sname, meta, device):
    """(meas (B, 8) m, mask (B, 8)) for a session's rows, from the orbit file written for its selection file."""
    sel = session_sel(sname)
    files = [json.loads(f.read_text()) for f in sorted((REPO / "results/stageG/ff_orbit").glob("orbit_*.json"))]
    d = [f for f in files if f["selection"] == sel]
    assert len(d) == 1, f"{sname}: no orbit file for selection {sel} (scripts/stageG_ff_orbit_data.py)"
    blocks = {b["run"]: b for b in json.loads((REPO / sel).read_text())}
    meas = np.full((len(meta), len(CH)), np.nan)
    for k, q in enumerate(meta):
        rec = d[0]["steps"].get(blocks[q["run"]]["steps"][q["step"]]["name"], {})
        meas[k] = [rec.get(c, np.nan) for c in CH]
    mask_all = np.isfinite(meas)
    mask = mask_all & np.array([c[0] in AXES for c in CH])[None, :]
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    return t(np.nan_to_num(meas) * 1e-3), t(mask.astype(float)), t(mask_all.astype(float))


def attach_orbit(m, meta):
    flat = list(m.s.segment.flattened().elements)
    names = [e.name.upper() for e in flat]
    assert any(e is m._tdc for e in flat), "flattened segment does not share the TDC element"
    idx = [names.index(e) for _, e in BPMS]
    pieces = [cheetah.Segment(flat[a + 1 if j else 0: b + 1]) for j, (a, b) in enumerate(zip([0] + idx[:-1], idx))]
    meas, mask, mask_all = orbit_rows(m.session, meta, m.base.device)
    m.__dict__["_orbit"] = {"pieces": pieces, "meas": meas, "mask": mask, "mask_all": mask_all}
    m.__dict__["_stash_on"] = False
    beam_fn = m._beam

    def _beam(knobs, rows):
        out = beam_fn(knobs, rows)
        if m.__dict__["_stash_on"]:
            m.__dict__["_stash"] = out
        return out
    m.__dict__["_beam"] = _beam


def offsets(m0):
    return SIG_C * m0.orbit_c


_mm = R.make_models


def make_models(sessions, *a, **k):
    out = _mm(sessions, *a, **k)
    models, metas = out[2], out[4]
    for m, meta in zip(models, metas):
        attach_orbit(m, meta)
    models[0].orbit_c = torch.nn.Parameter(torch.zeros(len(CH), dtype=torch.float64, device=models[0].base.device))
    if TERM is not None:
        j = list(sessions).index(opt["--gpsr"])
        blocks = {b["run"]: b for b in json.loads((REPO / session_sel(opt["--gpsr"])).read_text())}

        def base_rb(row):
            st = blocks[metas[j][row]["run"]]["steps"][metas[j][row]["step"]]
            return float(st["L1"]), float(st["L2_pdes"])
        TERM.attach(models[j], metas[j], dl2_0=float(opt["--gpsr-dl2"]), base_rb=base_rb)
        TERM.j = j
        print(f"GPSR term on session {opt['--gpsr']} (row {TERM.row}); runs {opt['--gpsr-runs']}, w {TERM.w}"
              + (f"; anchored: base L1 / L2 PDES {TERM.base_rb}, run L1 - base {[round(v, 2) for v in TERM.d_l1]}, "
                 f"PDES - base {[round(v, 2) for v in TERM.d_pdes]}, tau h {[round(v, 2) for v in TERM.tau]}"
                 if TERM.anchor else ""), flush=True)
    MODELS[:] = models
    nrow = ", ".join(f"{m.session} {int(m._orbit['mask'].any(1).sum())} rows" for m in models)
    print(f"orbit term: {nrow}; W {W:g}, sigma_n {SIG_N * 1e6:g} um, sigma_c {SIG_C * 1e3:g} mm, axes {AXES}", flush=True)
    return out


R.make_models = make_models


# ----------------------------------------------------------------------------- model orbit
def orbit_pred(m, beam, qd, qw):
    """(B, 8) charge-weighted centroids [m] at the four BPMs, TCAV off."""
    m._tdc.voltage = torch.zeros((), dtype=torch.float64, device=m.base.device)
    q = torch.cat([qd, qw], dim=1)
    qs = q.sum(-1)
    out, b = [], beam
    for seg in m._orbit["pieces"]:
        b = seg.track(b)
        out += [(b.x * q).sum(-1) / qs, (b.y * q).sum(-1) / qs]
    return torch.stack(out, -1)


def orbit_chi(m, pred, rows):
    o = m._orbit
    r = (o["meas"][rows] - pred - offsets(MODELS[0])) / SIG_N
    return (r.pow(2) * o["mask"][rows]).sum()


_cl = R.chunk_loss


def chunk_loss(m, t, rows, ntot, w_q, w_off):
    if "_orbit" not in m.__dict__:
        return _cl(m, t, rows, ntot, w_q, w_off)
    m.__dict__["_stash_on"] = True
    try:
        l = _cl(m, t, rows, ntot, w_q, w_off)
    finally:
        m.__dict__["_stash_on"] = False
    beam, qd, qw = m.__dict__.pop("_stash")
    chi = orbit_chi(m, orbit_pred(m, beam, qd, qw), rows)
    STATE["chi"][m.session] = STATE["chi"].get(m.session, 0.0) + float(chi.detach())
    return l + W * chi


R.chunk_loss = chunk_loss


@torch.no_grad()
def full_orbit(m, rows=None):
    """(B, 8) model orbit [m] over a session's rows (chunked)."""
    rows = list(range(m.base.shape[0])) if rows is None else list(rows)
    out = []
    for lo in range(0, len(rows), 2 * R.CHUNK):
        r = rows[lo:lo + 2 * R.CHUNK]
        beam, qd, qw = m._beam(m.knobs()[r], r)
        out.append(orbit_pred(m, beam, qd, qw))
    return torch.cat(out)


_sp = R.subspace_penalty


def subspace_penalty(models):
    m0 = models[0]
    l = _sp(models) + W * m0.orbit_c.pow(2).sum()
    gl = None
    if TERM is not None:
        gl, gmean = TERM.loss(models[TERM.j])
        l = l + gl
    STATE["calls"] += 1
    if STATE["calls"] % 20 == 1:
        n = {m.session: float(m._orbit["mask"].sum()) for m in models}
        print("  orbit chi2/n " + " ".join(f"{s} {v / max(n[s], 1):.2f}" for s, v in STATE["chi"].items())
              + "; c um " + " ".join(f"{v:+.0f}" for v in (offsets(m0) * 1e6).tolist())
              + "; correctors " + " | ".join(f"{m.session} " + " ".join(f"{float(v):+.4f}" for k, v in
                                                                       zip(m.ff_keys, m.ff_values()) if k in R.FF_CORRECTORS)
                                             for m in models)
              + (f"; GPSR L1 {gmean:.4f}" if gl is not None else "")
              + (f" (run dL1 {' '.join(f'{v:+.2f}' for v in TERM.params(models[TERM.j])['run_dl1_deg'])}, dL2 "
                 f"{' '.join(f'{v:+.2f}' for v in TERM.params(models[TERM.j])['run_dl2_deg'])})"
                 if gl is not None and TERM.anchor else ""), flush=True)
    STATE["chi"] = {}
    return l


R.subspace_penalty = subspace_penalty


# ----------------------------------------------------------------------------- starts
def _set_raw(m, j, delta_norm):
    s = m.s
    lo = getattr(s, "bound_lo", None)
    b = (s.bound_hi[j] if delta_norm >= 0 else lo[j]) if lo is not None else s.bound_norm[j]
    t = max(-0.98, min(0.98, float(delta_norm) / max(float(b), 1e-12)))
    mask = getattr(m, "sess_mask", None)
    if mask is not None and bool(mask[j]):    # variant A: a per-session input lives in the session's own raw values
        m.delta_sess_raw[j] = math.atanh(t)
    else:
        m.delta_raw[j] = math.atanh(t)


@torch.no_grad()
def random_start(models, seed):
    rng = np.random.default_rng(5000 + seed)
    for m in models:
        keys = m.s.norm["knob_keys"]
        for j, k in enumerate(m.s.fit_knobs):
            jj = keys.index(k)
            lo, hi = float(m.s.norm["knob_low"][jj]), float(m.s.norm["knob_high"][jj])
            if k in OFFSETS:
                d = (rng.uniform(-BOX_M, BOX_M) - lo) / (hi - lo) - float(m.base[0, jj])
            else:
                d = rng.normal() * float(m.s.sigma_norm[j])
            _set_raw(m, j, d)
        p = torch.as_tensor(rng.normal(size=len(m.ff_keys)), dtype=torch.float64, device=m.ff_pull.device)
        b = getattr(m, "ff_bound", None)
        if b is not None:
            fin = torch.isfinite(b)
            bb = torch.where(fin, b, torch.ones_like(b))
            p = torch.where(fin, bb * torch.atanh((p / bb).clamp(-0.95, 0.95)), p)
        m.ff_pull.copy_(p)
    for m in models:                          # after every draw: shared inputs hold the last session's draw
        val = dict(zip(m.s.fit_knobs, (m.delta_norm / m.s.sigma_norm).tolist()))
        print(f"random start {m.session} (seed {seed}): offsets [mm] "
              + " ".join(f"{k[:6]} {phys(m, k):+.2f}" for k in OFFSETS if k in val), flush=True)


def phys(m, k, scale=1e3):
    keys = m.s.norm["knob_keys"]
    jj, j = keys.index(k), m.s.fit_knobs.index(k)
    lo, hi = float(m.s.norm["knob_low"][jj]), float(m.s.norm["knob_high"][jj])
    return (lo + (float(m.base[0, jj]) + float(m.delta_norm[j])) * (hi - lo)) * scale


@torch.no_grad()
def presteer(models, h=0.01):
    """Corrector settings per session + c by weighted linear least squares on the orbit loss (with the corrector
    ridge prior lam x pull^2 and the c prior); correctors inside 0.95 of their bound, then c alone again."""
    lam = float(R.LAMBDA_REACH or 1e-4)
    blocks = []
    for m in models:
        pred0 = full_orbit(m)
        B = m.base.shape[0]
        sub = sorted(set(np.linspace(0, B - 1, min(B, 8)).round().astype(int).tolist()))
        cj = [m.ff_keys.index(k) for k in R.FF_CORRECTORS]
        resp = []
        for j in cj:
            m.ff_base[j] += h
            p = full_orbit(m, sub)
            m.ff_base[j] -= h
            resp.append(((p - pred0[sub]) / h).mean(0))
        blocks.append((m, pred0, torch.stack(resp, 1), cj))       # resp (8, 4) [m per kG.m]
    ns = len(models)
    nz = 4 * ns + len(CH)

    def solve(fix_corr):
        A, y = [], []
        for s, (m, pred0, Rm, cj) in enumerate(blocks):
            o = m._orbit
            r0 = (o["meas"] - pred0).cpu().numpy()
            mk = o["mask"].cpu().numpy()
            Rn = Rm.cpu().numpy()
            for k in range(r0.shape[0]):
                for c in range(len(CH)):
                    if not mk[k, c]:
                        continue
                    a = np.zeros(nz)
                    if not fix_corr:
                        a[4 * s:4 * s + 4] = Rn[c]
                    a[4 * ns + c] = 1.0
                    A.append(a / SIG_N), y.append(r0[k, c] / SIG_N)
            if not fix_corr:                                  # ridge: lam / W x ((v - base) / sigma)^2
                sg = m.ff_sigma.cpu().numpy()[cj]
                p0 = m.ff_pulls().cpu().numpy()[cj]
                for i in range(4):
                    a = np.zeros(nz)
                    a[4 * s + i] = math.sqrt(lam / W) / sg[i]
                    A.append(a), y.append(-math.sqrt(lam / W) * p0[i])
        for c in range(len(CH)):
            a = np.zeros(nz)
            a[4 * ns + c] = 1.0 / SIG_C
            A.append(a), y.append(0.0)
        A, y = np.array(A), np.array(y)
        if fix_corr:
            keep = np.r_[np.zeros(4 * ns, bool), np.ones(len(CH), bool)]
            z = np.zeros(nz)
            z[keep] = np.linalg.lstsq(A[:, keep], y, rcond=None)[0]
            return z
        return np.linalg.lstsq(A, y, rcond=None)[0]

    def report(tag, z):
        parts = []
        for s, (m, pred0, Rm, cj) in enumerate(blocks):
            o = m._orbit
            dv = torch.as_tensor(z[4 * s:4 * s + 4], dtype=torch.float64, device=m.base.device)
            r = (o["meas"] - pred0 - (Rm @ dv) - torch.as_tensor(z[4 * ns:], dtype=torch.float64, device=m.base.device))
            mk = o["mask"]
            rms = ((r.pow(2) * mk).sum(0) / mk.sum(0).clamp_min(1)).sqrt() * 1e6
            parts.append(f"{m.session} rms um " + " ".join(f"{c} {v:.0f}" for c, v in zip(CH, rms.tolist())))
        print(f"  pre-steer {tag}: " + "; ".join(parts), flush=True)

    report("start", np.r_[np.zeros(4 * ns), (offsets(models[0])).cpu().numpy()])
    z = solve(False)
    clipped = []
    for s, (m, pred0, Rm, cj) in enumerate(blocks):
        p = m.ff_pulls().clone()
        b = getattr(m, "ff_bound", None)
        for i, j in enumerate(cj):
            pn = float(p[j]) + z[4 * s + i] / float(m.ff_sigma[j])
            bj = float(b[j]) if b is not None and math.isfinite(float(b[j])) else None
            if bj is not None and abs(pn) > 0.95 * bj:
                clipped.append(f"{m.session}:{m.ff_keys[j]}")
                pn = math.copysign(0.95 * bj, pn)
            z[4 * s + i] = (pn - float(p[j])) * float(m.ff_sigma[j])
            m.ff_pull[j] = bj * math.atanh(pn / bj) if bj is not None else pn
    if clipped:
        print(f"  pre-steer: correctors at 0.95 of the bound: {', '.join(clipped)}", flush=True)
    report("correctors", np.r_[z[:4 * ns], z[4 * ns:]])
    blocks = [(m, full_orbit(m), Rm, cj) for (m, _, Rm, cj) in blocks]
    zc = solve(True)                                          # c alone, around the steered orbit
    models[0].orbit_c.copy_(torch.as_tensor(zc[4 * ns:] / SIG_C, dtype=torch.float64))
    report("final", np.r_[np.zeros(4 * ns), zc[4 * ns:]])
    for m in models:
        print(f"  pre-steer {m.session} correctors [kG.m]: " + " ".join(
            f"{k} {float(v):+.4f} ({float(p):+.2f} sig)" for k, v, p in zip(m.ff_keys, m.ff_values(), m.ff_pulls())
            if k in R.FF_CORRECTORS), flush=True)
    print("  pre-steer c [um]: " + " ".join(f"{c} {v:+.0f}" for c, v in zip(CH, (offsets(models[0]) * 1e6).tolist())),
          flush=True)


_fm = R.fit_multi


def fit_multi(models, tgts, cfg, cfg_d2, iters, variant, seed=0, lr=0.04):
    if "--random-start" in flags and not (INIT and seed == SEED0):
        random_start(models, seed)
    if "--no-presteer" not in flags:
        presteer(models)
    return _fm(models, tgts, cfg, cfg_d2, iters, variant, seed=seed, lr=lr)


R.fit_multi = fit_multi


# ----------------------------------------------------------------------------- summary
_summary = R.summary


def summary(models, runs_of, metas):
    out = _summary(models, runs_of, metas)
    m0 = models[0]
    orb = {"w": W, "sigma_n_um": SIG_N * 1e6, "sigma_c_mm": SIG_C * 1e3, "channels": CH, "axes": AXES,
           "c_um": dict(zip(CH, (offsets(m0) * 1e6).tolist())), "sessions": {}}
    for m, meta in zip(models, metas):
        pred = full_orbit(m)
        o = m._orbit
        r = (o["meas"] - pred - offsets(m0)) * o["mask"]
        mk = o["mask"]
        orb["sessions"][m.session] = {
            "chi2": float((r.pow(2) / SIG_N ** 2).sum()), "n": int(mk.sum()),
            "rms_um": dict(zip(CH, (((r.pow(2)).sum(0) / mk.sum(0).clamp_min(1)).sqrt() * 1e6).tolist())),
            "mean_resid_um": dict(zip(CH, ((r.sum(0) / mk.sum(0).clamp_min(1)) * 1e6).tolist())),
            "correctors_kGm": {k: float(v) for k, v in zip(m.ff_keys, m.ff_values()) if k in R.FF_CORRECTORS},
            "rows": [{"run": q["run"], "step": q["step"], "meas_um": (o["meas"][k] * 1e6).tolist(),
                      "model_um": (pred[k] * 1e6).tolist(), "mask": o["mask"][k].tolist(),
                      "mask_all": o["mask_all"][k].tolist()} for k, q in enumerate(meta)]}
        s = orb["sessions"][m.session]
        print(f"FINAL orbit {m.session}: chi2/n {s['chi2'] / max(s['n'], 1):.2f}; rms um "
              + " ".join(f"{c} {v:.0f}" for c, v in s["rms_um"].items()), flush=True)
        un = (o["mask_all"] - o["mask"]).clamp_min(0)            # recorded but not fitted (--orbit-axes)
        if float(un.sum()) > 0:
            ru = (o["meas"] - pred) * un
            mu = ru.sum(0) / un.sum(0).clamp_min(1)
            rd = (ru - mu) * un                                  # about the session mean (no BPM offset fitted)
            s["unfitted"] = {"mean_resid_um": dict(zip(CH, (mu * 1e6).tolist())),
                             "rms_about_mean_um": dict(zip(CH, ((rd.pow(2).sum(0) / un.sum(0).clamp_min(1)).sqrt()
                                                                 * 1e6).tolist()))}
            print(f"FINAL orbit {m.session} unfitted: " + " ".join(
                f"{c} mean {s['unfitted']['mean_resid_um'][c]:+.0f} rms {s['unfitted']['rms_about_mean_um'][c]:.0f}"
                for c in CH if float(un[:, CH.index(c)].sum()) > 0), flush=True)
    print("FINAL c um " + " ".join(f"{c} {v:+.0f}" for c, v in orb["c_um"].items()), flush=True)
    out["orbit"] = orb
    if TERM is not None:
        m = models[TERM.j]
        with torch.no_grad():
            _, mean = TERM.loss(m)
        out["gpsr"] = {"session": opt["--gpsr"], "params": TERM.params(m), "mean_L1": mean, "per_run_L1": TERM.last,
                       "w": TERM.w, "lam_g": TERM.lam_g, "runs": opt["--gpsr-runs"].split(","), "priors": TERM.pri}
        print(f"FINAL GPSR mean L1 {mean:.4f}; {json.dumps(TERM.params(m))}", flush=True)
    return out


R.summary = summary

if __name__ == "__main__":
    sys.argv = [R.__file__] + rest
    R.main()
