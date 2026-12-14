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

6. Continuation (12-08): --cont-from FIT_JSON restores, at the --init-state start, what the saved `state` does not hold
   (orbit offsets c and every DTOTR1 nuisance, from FIT_JSON's best restart) and skips the pre-steer (it would overwrite
   the loaded FF correctors); --cont-lr LR sets that start's learning rate (LR 0 with --iters 1 = a gate: every term
   reported at the restored start).
7. Optimiser (Ryan 12-08; tested 12-08 .. 12-12, failmode_1207/cont/ and ka/): --v2-warmup N (linear ramp), --v2-clip
   (Adam on the VALUE of every tanh-bounded tensor, clipped to its window; model, priors and saved state unchanged),
   --v2-stop grad (hold the rate; halve when the gain per unit summed rate over --v2-window iterations falls below
   --v2-frac of its value at the level's start; the same test stops the fit at --v2-floor), the lowest-total state
   restored at the end; --v2-gradcheck PATH; --v2-hold-ff KEY,.. (FF settings held at their readbacks, package A);
   --v2-knob-lambda X (the knob prior re-weighted by X, the 8 offsets excluded; FF settings keep lambda_reach;
   shared-input fits only, package S); --v2-ref-defer K (off by default; 12-11: the old rule kept). A level whose
   reference gain is <= 0 halves at once. With none of the --v2 switches the iterates follow the core cosine loop (to
   rounding), but the lowest-total state seen is still restored and appended to the history. Production fits since
   12-14 (Ryan): --v2-warmup 20 --v2-clip --v2-stop grad with --iters ~1600 as the cap.

  stageG_orbit_fit.py [--orbit-w 1e-3] [--orbit-sigma-um 50] [--offset-sigma-mm 0.15] [--orbit-axes xy] [--no-presteer]
      [--random-start] [--q6e -145] [--gpsr SESSION [--gpsr-w 1] [--gpsr-runs R,..] [--gpsr-iso-blur]
      [--gpsr-dl2 0] [--gpsr-lam 0.01] [--gpsr-anchor [--gpsr-off-sigma 1] [--gpsr-drift-sigma 1]] [--gpsr-per-dipole] [--gpsr-nu0 C]]
      [--cont-from FIT_JSON [--cont-lr LR] [--v2-gradcheck PATH]] [--v2-warmup N] [--v2-clip] [--v2-stop cosine|grad
      [--v2-window 20] [--v2-frac 0.25] [--v2-floor 0.002] [--v2-ref-defer 0]] [--v2-hold-ff KEY,..] [--v2-knob-lambda X]
      ++ <run_stageE_fit.py args>
"""
import json
import math
import time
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
       "--gpsr-nu0": None, "--cont-from": None, "--cont-lr": None,
       "--v2-warmup": "0", "--v2-stop": "cosine", "--v2-window": "20", "--v2-frac": "0.25", "--v2-floor": "0.002", "--v2-ref-defer": "0",
       "--v2-gradcheck": None, "--v2-hold-ff": "", "--v2-knob-lambda": None}
flags = set()
i = 0
while i < len(mine):
    if mine[i] in ("--no-presteer", "--random-start", "--gpsr-iso-blur", "--gpsr-anchor", "--gpsr-per-dipole", "--v2-clip"):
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


@torch.no_grad()
def restore_unsaved(models, path):
    """orbit_c and the gpsr_* DTOTR1 nuisances from a fit JSON's best restart (not in its saved state)"""
    d = json.loads(Path(path).read_text())
    f = min(d["fits"], key=lambda q: q["final_img_loss"])
    c_um = f["orbit"]["c_um"]
    models[0].orbit_c.copy_(torch.as_tensor([c_um[c] * 1e-6 / SIG_C for c in CH], dtype=torch.float64))
    if TERM is not None:
        g, m = f["gpsr"]["params"], models[TERM.j]
        assert f["gpsr"]["session"] == opt["--gpsr"], (f["gpsr"]["session"], opt["--gpsr"])
        m.gpsr_dl2.fill_(g["dl2_deg"])
        m.gpsr_dl1.fill_(g["dl1_deg"])
        m.gpsr_lblur.copy_(torch.as_tensor([math.log(v) for v in g["blur_px_rows_cols"]], dtype=torch.float64))
        m.gpsr_lnu.copy_(torch.as_tensor([math.log(v) for v in g["nu"]], dtype=torch.float64).reshape(m.gpsr_lnu.shape))
        m.gpsr_lstreak.copy_(torch.as_tensor([math.log(v) for v in g["streak"]], dtype=torch.float64).reshape(m.gpsr_lstreak.shape))
        m.gpsr_phase.fill_(g["phase_deg"])
        if TERM.anchor:
            m.gpsr_rate.copy_(torch.as_tensor(g["rate_deg_h"], dtype=torch.float64))
        back = TERM.params(m)
        for k in ("dl2_deg", "dl1_deg", "blur_px_rows_cols", "nu", "streak", "phase_deg") + (("rate_deg_h",) if TERM.anchor else ()):
            assert np.allclose(np.asarray(back[k], float), np.asarray(g[k], float), rtol=0, atol=1e-9), (k, back[k], g[k])
    print(f"  cont: restored orbit_c and the DTOTR1 nuisances from {path}; pre-steer skipped", flush=True)


# ----------------------------------------------------------------------------- v2 optimiser (12-08, Ryan's decisions)
# Switches (all off = the core loop of run_stageE_fit.fit_multi, cosine schedule):
#   --v2-warmup N   linear rate ramp over the first N iterations
#   --v2-clip       Adam on the VALUE of every trainable tanh-bounded tensor (w = tanh(raw), or c + b tanh((raw - c) / b)),
#                   gradient by the chain rule, value clipped to its window after each step, raw = inverse(w); the model,
#                   priors and the saved-state format (tanh arguments) are unchanged
#   --v2-stop grad  instead of the cosine: hold the rate; within each rate level, s = gain of the best-so-far total over
#                   the last W iterations / summed rate over them; s_ref = s over the level's first W iterations; halve
#                   when s < FRAC x s_ref; at the floor the same test stops the fit (Ryan 12-08 ~16:50 "Test gradient-based")
#   --v2-window W (20), --v2-frac FRAC (0.25), --v2-floor RATE (0.002)
# Always: the lowest-total state seen is restored at the end and its total appended to the history (= loss_last).
#   --v2-gradcheck PATH (with --cont-from and --init-state): before the run, central differences of the total against
#                   the value-space gradient for one entry of each bound type; the fit then runs as asked (--cont-lr,
#                   --iters). Its total check needs the source written by this loop with the same seed.
V2_INFO = {}
V2_OFFS = [f"{s}_{a}Offset" for s in ("S1EL", "S2EL", "S2ER", "S1ER") for a in "xy"]
EPS_V2 = 1e-9


def _v2_specs(models):
    """(raw tensor, kind, b, c, name) for every trainable tanh-bounded tensor, deduplicated by id"""
    seen, out = set(), []

    def add(p, kind, b, c, name):
        if p is None or not p.requires_grad or id(p) in seen:
            return
        seen.add(id(p))
        out.append((p, kind, b, c, name))
    for m in models:
        s = m.session
        add(m.delta_raw, "t", None, None, f"{s}:delta_raw")
        if getattr(m, "sess_mask", None) is not None:
            add(m.delta_sess_raw, "t", None, None, f"{s}:delta_sess_raw")
        if getattr(m, "veff_bound", None) is not None:
            add(m.veff_frac, "t", None, None, f"{s}:veff_frac")
        if getattr(m, "sign_v_bound", 0.0):
            add(m.sign_v_frac, "t", None, None, f"{s}:sign_v_frac")
        fb = getattr(m, "ff_bound", None)
        if getattr(m, "ff_pull", None) is not None and fb is not None:
            p = m.ff_pull
            add(p, "b", fb.to(p).clone(), torch.zeros_like(p), f"{s}:ff_pull")
        if getattr(m, "l2_gain_bound", None) is not None:
            p = m.l2_gain_m1
            add(p, "b", torch.full_like(p, float(m.l2_gain_bound)), torch.zeros_like(p), f"{s}:l2_gain_m1")
        if getattr(m, "session_bound", None) is not None:
            for key, mu, sg in (("l1_session_deg", "l1_session_mu", "l1_session_sigma"),
                                ("l2_session_deg", "l2_session_mu", "l2_session_sigma")):
                p = getattr(m, key, None)
                if p is not None and hasattr(m, mu):
                    b = (m.session_bound * torch.as_tensor(getattr(m, sg), dtype=p.dtype, device=p.device)).expand_as(p).clone()
                    c = torch.as_tensor(getattr(m, mu), dtype=p.dtype, device=p.device).expand_as(p).clone()
                    add(p, "b", b, c, f"{s}:{key}")
    return out


def _v2_bb(b):
    fin = torch.isfinite(b)
    return fin, torch.where(fin, b, torch.ones_like(b))


def _v2_to_w(p, kind, b, c):
    if kind == "t":
        return torch.tanh(p)
    fin, bb = _v2_bb(b)
    return torch.where(fin, c + bb * torch.tanh((p - c) / bb), p)


def _v2_to_raw(w, kind, b, c):
    if kind == "t":
        return torch.atanh(w.clamp(-1 + EPS_V2, 1 - EPS_V2))
    fin, bb = _v2_bb(b)
    return torch.where(fin, c + bb * torch.atanh(((w - c) / bb).clamp(-1 + EPS_V2, 1 - EPS_V2)), w)


def _v2_draw_dw(w, kind, b, c):
    if kind == "t":
        return 1.0 / (1.0 - w * w)
    fin, bb = _v2_bb(b)
    z = (w - c) / bb
    return torch.where(fin, 1.0 / (1.0 - z * z), torch.ones_like(w))


def _v2_clip(w, kind, b, c):
    if kind == "t":
        return w.clamp(-1 + EPS_V2, 1 - EPS_V2)
    fin, bb = _v2_bb(b)
    lo, hi = c - bb * (1 - EPS_V2), c + bb * (1 - EPS_V2)
    return torch.where(fin, torch.maximum(torch.minimum(w, hi), lo), w)


def _v2_loss(models, tgts, cfg, cfg_d2, variant, sels):
    """total and image part of one full pass, gradients accumulated (the core loop's loss, unchanged)"""
    lam, lam_cal = float(R.LAMBDA_REACH or cfg_d2["lambda_reach"]), float(cfg_d2["lambda_cal"])
    w_q, w_off = float(cfg.get("w_charge_split", 0.1)), float(cfg.get("w_off", 0.1))
    ntot = sum(len(s) for s in sels)
    tot = 0.0
    for m, t, sel in zip(models, tgts, sels):
        pair = [(m, 1.0)] if getattr(m, "twin", None) is None else [(m, 0.5), (m.twin, 0.5)]
        for lo in range(0, len(sel), R.CHUNK):
            rows = sel[lo:lo + R.CHUNK].tolist()
            for mm, w in pair:
                l = w * R.chunk_loss(mm, t, rows, ntot, w_q, w_off)
                l.backward()
                tot += float(l.detach())
    D3 = R.D3
    l_nuis = sum(R._nuisance_prior(m, getattr(m, "run_sigma_deg", D3.L2_SIGMA_DEG), None, None, None, None,
                                   getattr(m, "run_sigma_deg", D3.L1_SIGMA_DEG)) for m in models)
    l_cal = sum(R._nuisance_prior(m, 0.0, R.NU_Y_SIGMA.get(m.session, cfg.get("nu_y_prior_sigma")), None, None,
                                  cfg.get("dtr_prior_sigma_frac") if (k == 0 or variant == "B") else None,
                                  D3.L1_SIGMA_DEG, latent=False) for k, m in enumerate(models))
    l_sess = sum((((m.l1_session() - m.l1_session_mu) / m.l1_session_sigma) ** 2) for m in models
                 if getattr(m, "l1_session_deg", None) is not None)
    l_sess = l_sess + sum((((m.l2_session() - m.l2_session_mu) / m.l2_session_sigma) ** 2) for m in models
                          if getattr(m, "l2_session_deg", None) is not None)
    l_sess = l_sess + sum(((m.veff_fraction() / R.VEFF_SIGMA[m.session]) ** 2) for m in models if m.session in R.VEFF_SIGMA)
    l_ff = sum(m.ff_chi2() for m in models)
    kp = R.knob_prior(models, variant)
    if opt["--v2-knob-lambda"] is None:
        k_term = lam * kp
    else:   # package S (Ryan 12-09): the machine inputs' prior weighted by --v2-knob-lambda; the 8 beam-sextupole offsets
        #     (the target; their priors carry the mover setpoints and the pair values) keep lambda_reach
        m0 = models[0]
        assert getattr(m0, "sess_mask", None) is not None, "--v2-knob-lambda needs a shared-input fit (variant A, --session-knobs)"
        names = list(m0.s.fit_knobs)
        oi = [names.index(k) for k in V2_OFFS if k in names]
        assert all(not bool(m0.sess_mask[j]) for j in oi), "offsets must be shared inputs"
        kp_off = ((m0.bounded(m0.delta_raw) / m0.s.sigma_norm) ** 2)[oi].sum()
        k_term = float(opt["--v2-knob-lambda"]) * (kp - kp_off) + lam * kp_off
    pen = (k_term + lam * (l_nuis + l_sess + l_ff) + lam_cal * l_cal
           + lam_cal * models[0].blur_chi2() + R.subspace_penalty(models))
    pen.backward()
    return tot + float(pen.detach()), tot


def _v2_project_blocks(models):
    with torch.no_grad():          # D1203 block offsets: zero mean over the blocks, hard limit at 2 sigma (as the core)
        for m in models:
            b = getattr(m, "run_sigma_deg", None)
            for p in ((m.l1_shift_deg, m.l2_shift_deg) if b is not None else ()):
                if p.requires_grad and p.numel() > 1:
                    p.sub_(p.mean()).clamp_(-2.0 * b, 2.0 * b)


def _hold_ff(models):
    """--v2-hold-ff: the named FF settings at their readbacks (pull 0); returns the (model, entry) list whose gradient
    the loop zeroes. Unknown keys are reported."""
    hold = [k for k in opt["--v2-hold-ff"].split(",") if k]          # FF settings held at their readbacks (pull 0)
    held, found = [], set()
    for m in models:
        for k in hold:
            if getattr(m, "ff_keys", None) and k in m.ff_keys:
                held.append((m, m.ff_keys.index(k)))
                found.add(k)
    with torch.no_grad():
        for m, e in held:
            m.ff_pull[e] = 0.0
    if hold:
        miss = [k for k in hold if k not in found]
        print(f"  v2: FF settings held at readback: {hold} ({len(held)} entries)" + (f"; NOT FOUND: {miss}" if miss else ""), flush=True)
    return held


def fit_multi_v2(models, tgts, cfg, cfg_d2, iters, variant, seed=0, lr=0.04):
    params = R.unique_params(models)
    pid = {id(q) for q in params}
    clip = "--v2-clip" in flags
    specs = _v2_specs(models) if clip else []
    sid = {id(p) for p, *_ in specs}
    assert sid <= pid, "a bounded tensor is not trainable"
    free = [q for q in params if id(q) not in sid]
    held = _hold_ff(models)
    ws = [_v2_to_w(p.detach(), k, b, c).clone().requires_grad_(True) for p, k, b, c, _ in specs]
    opt_ = torch.optim.Adam(free + ws, lr=lr)
    in_adam = {id(q) for g in opt_.param_groups for q in g["params"]}
    assert not (sid & in_adam), "bounded raw tensors are also in Adam's list"
    warm = int(opt["--v2-warmup"])
    stop = opt["--v2-stop"]
    assert stop in ("cosine", "grad"), stop
    win, frac, floor = int(opt["--v2-window"]), float(opt["--v2-frac"]), float(opt["--v2-floor"])
    defer = int(opt["--v2-ref-defer"])
    eta_min = lr * 0.05
    rng = np.random.default_rng(seed)
    info = {"warmup": warm, "clip": clip, "stop": stop, "window": win, "frac": frac, "floor": floor, "lr0": lr, "ref_defer": defer,
            "bounded": [n for *_, n in specs], "levels": [], "stopped": None}
    print(f"  v2: warm-up {warm}, clip {clip} ({len(specs)} bounded tensors: {[n for *_, n in specs]}), stop {stop}"
          + (f" (window {win}, frac {frac}, floor {floor})" if stop == "grad" else ""), flush=True)
    hist, lrs, bests = [], [], []
    best, best_img, best_i, snap = float("inf"), None, -1, None
    level_lr, level_i0, s_ref = lr, warm, None
    gain_i0 = None          # --v2-ref-defer: the level's first improvement of the best-so-far total
    for i in range(iters):
        base_lr = (eta_min + (lr - eta_min) * (1 + math.cos(math.pi * i / iters)) / 2) if stop == "cosine" else level_lr
        lr_i = base_lr * min(1.0, (i + 1) / warm) if warm > 0 else base_lr
        for g in opt_.param_groups:
            g["lr"] = lr_i
        opt_.zero_grad()
        for p, *_ in specs:
            p.grad = None
        sub = R.SUBSET and i < iters * (1.0 - R.SUBSET_TAIL)
        sels = [np.sort(rng.permutation(m.base.shape[0])[:max(1, int(round(R.SUBSET * m.base.shape[0])))]) if sub
                else np.arange(m.base.shape[0]) for m in models]
        tot, img_part = _v2_loss(models, tgts, cfg, cfg_d2, variant, sels)
        for m, e in held:
            if m.ff_pull.grad is not None:
                m.ff_pull.grad[e] = 0.0
        if tot < best:
            best, best_img, best_i = tot, img_part, i
            snap = [q.detach().clone() for q in params]
        if clip:
            with torch.no_grad():
                for (p, k, b, c, _), w in zip(specs, ws):
                    w.grad = None if p.grad is None else p.grad * _v2_draw_dw(w.detach(), k, b, c)
        opt_.step()
        with torch.no_grad():
            for (p, k, b, c, _), w in zip(specs, ws):
                w.copy_(_v2_clip(w, k, b, c))
                p.copy_(_v2_to_raw(w, k, b, c))
        _v2_project_blocks(models)
        hist.append((tot, img_part))
        lrs.append(lr_i)
        bests.append(best)
        if R.PROGRESS and (i % R.PROGRESS == 0 or i == iters - 1):
            print(f"  iter {i:4d}: loss {tot:.4f} img {img_part:.4f} lr {lr_i:.5f} ({time.strftime('%H:%M:%S')})", flush=True)
        if stop == "grad" and defer > 0 and i >= level_i0 and s_ref is None:
            if gain_i0 is None and i > level_i0 and bests[i] < bests[level_i0]:
                gain_i0 = i
            if gain_i0 is None and i >= level_i0 + win * (1 + defer):
                rec = {"at": i, "lr": level_lr, "s": 0.0, "s_ref": None, "plateau": True}
                info["levels"].append({"lr": level_lr, "start": level_i0, "ref_at": None, "s_ref": None, "end": rec})
                if level_lr > floor * (1 + 1e-9):
                    level_lr, level_i0, s_ref, gain_i0 = max(level_lr / 2, floor), i, None, None
                    print(f"  v2: iteration {i}: no gain in {(1 + defer) * win} iterations: rate -> {level_lr:.5f}", flush=True)
                    continue
                info["stopped"] = rec
                print(f"  v2: iteration {i}: no gain in {(1 + defer) * win} iterations at the floor: STOP", flush=True)
                break
            if gain_i0 is not None and i == gain_i0 + win:
                s_ref = (bests[i - win] - bests[i]) / max(sum(lrs[i - win:i]), 1e-12)
                info["levels"].append({"lr": level_lr, "start": level_i0, "first_gain": gain_i0, "ref_at": i, "s_ref": s_ref})
                print(f"  v2: level lr {level_lr:.5f} from iteration {level_i0}, first gain at {gain_i0}: s_ref {s_ref:.5f} at {i}", flush=True)
                continue
        if stop == "grad" and defer > 0 and s_ref is None:
            pass
        elif stop == "grad" and i >= level_i0 + win:
            s = (bests[i - win] - bests[i]) / max(sum(lrs[i - win:i]), 1e-12)
            if s_ref is None:
                s_ref = s
                info["levels"].append({"lr": level_lr, "start": level_i0, "ref_at": i, "s_ref": s_ref})
                print(f"  v2: level lr {level_lr:.5f} from iteration {level_i0}: s_ref {s_ref:.5f} at {i}", flush=True)
            elif s_ref <= 0 or s < frac * s_ref:
                rec = {"at": i, "lr": level_lr, "s": s, "s_ref": s_ref}
                info["levels"][-1]["end"] = rec
                if level_lr > floor * (1 + 1e-9):
                    level_lr, level_i0, s_ref, gain_i0 = max(level_lr / 2, floor), i, None, None
                    print(f"  v2: iteration {i}: s {s:.5f} < {frac} x s_ref {rec['s_ref']:.5f}: rate -> {level_lr:.5f}", flush=True)
                else:
                    info["stopped"] = rec
                    print(f"  v2: iteration {i}: s {s:.5f} < {frac} x s_ref {rec['s_ref']:.5f} at the floor: STOP", flush=True)
                    break
    if snap is None:        # no finite total in any iteration (or no iteration): keep the state, record the last total
        last = hist[-1] if hist else (float("nan"), float("nan"))
        print(f"  v2: no finite total in {len(lrs)} iterations; nothing to restore", flush=True)
        best, best_img = last
    else:
        with torch.no_grad():
            for q, sv in zip(params, snap):
                q.copy_(sv)
    hist.append((best, best_img))
    info.update({"iters_run": len(lrs), "best": best, "best_iter": best_i, "lr_hist": lrs})
    print(f"  v2: {len(lrs)} iterations, lowest total {best:.6f} at iteration {best_i} (restored; appended to the history)", flush=True)
    V2_INFO.clear()
    V2_INFO.update(info)
    return hist


def v2_gradcheck(models, tgts, cfg, cfg_d2, variant, path, ref_total):
    """central differences of the total vs the value-space gradient, one entry per bound type (log 12-08 16:5x)"""
    specs = _v2_specs(models)
    sels = [np.arange(m.base.shape[0]) for m in models]
    params = R.unique_params(models)

    def zero():
        for q in params:
            q.grad = None
    zero()
    tot0, _ = _v2_loss(models, tgts, cfg, cfg_d2, variant, sels)
    print(f"  gradcheck: total {tot0:.8f} (source loss_last {ref_total:.8f}, diff {tot0 - ref_total:+.2e})", flush=True)
    picks, covered = [], set()
    m0 = models[0]
    names = list(m0.s.fit_knobs)
    for (p, k, b, c, n) in specs:                    # one entry per tensor kind (first session that has it)
        attr = n.split(":")[1]
        if attr in covered:
            continue
        covered.add(attr)
        if attr == "delta_raw":
            for key in ("S2EL_yOffset", "S2ER_yOffset"):          # an interior offset and one near its limit
                picks.append((p, k, b, c, n, names.index(key), key))
        elif attr == "delta_sess_raw":
            mm = [m for m in models if f"{m.session}:delta_sess_raw" == n][0]
            j = int(torch.nonzero(mm.sess_mask)[0])
            picks.append((p, k, b, c, n, j, names[j]))
        elif attr == "ff_pull":
            fin = torch.isfinite(b).flatten()
            if bool(fin.any()):
                picks.append((p, k, b, c, n, int(torch.nonzero(fin)[0]), "finite bound"))
            if bool((~fin).any()):
                picks.append((p, k, b, c, n, int(torch.nonzero(~fin)[0]), "no bound"))
        else:
            picks.append((p, k, b, c, n, 0, ""))
    grads = {}
    with torch.no_grad():
        for (p, k, b, c, n, e, lab) in picks:
            w = _v2_to_w(p.detach(), k, b, c).flatten()
            g = (p.grad.flatten()[e] * _v2_draw_dw(w[e:e + 1], k, b if b is None else b.flatten()[e:e + 1],
                                                     c if c is None else c.flatten()[e:e + 1])[0]) if p.grad is not None else torch.tensor(0.0)
            grads[(n, e)] = float(g)
    rows = []
    for (p, k, b, c, n, e, lab) in picks:
        with torch.no_grad():
            raw0 = p.detach().clone()
            w0 = _v2_to_w(raw0, k, b, c).flatten()
            scale = 1.0 if (k == "t" or not bool(torch.isfinite(b.flatten()[e]))) else float(b.flatten()[e])
            d = 1e-4 * scale
        L = {}
        for sgn in (+1, -1):
            with torch.no_grad():
                w = w0.clone()
                w[e] = w0[e] + sgn * d
                p.copy_(_v2_to_raw(w.reshape(raw0.shape), k, b, c))
            zero()
            L[sgn], _ = _v2_loss(models, tgts, cfg, cfg_d2, variant, sels)
        with torch.no_grad():
            p.copy_(raw0)
        fd = (L[+1] - L[-1]) / (2 * d)
        an = grads[(n, e)]
        rel = abs(fd - an) / max(abs(an), abs(fd), 1e-12)
        rows.append({"tensor": n, "entry": e, "label": lab, "kind": k, "w": float(w0[e]), "step": d,
                     "analytic": an, "fd": fd, "rel_err": rel})
        print(f"  gradcheck: {n}[{e}] {lab} ({k}, w {float(w0[e]):+.4f}): value-space grad {an:+.6e}, central diff {fd:+.6e}, "
              f"rel err {rel:.2e} ({time.strftime('%H:%M:%S')})", flush=True)
    zero()
    ok = abs(tot0 - ref_total) < 1e-6 and all(r["rel_err"] < 0.05 or max(abs(r["analytic"]), abs(r["fd"])) < 1e-6 for r in rows)
    Path(path).write_text(json.dumps({"total": tot0, "ref_total": ref_total, "rows": rows, "pass": ok}, indent=1))
    print(f"  gradcheck: {'PASS' if ok else 'FAIL'} -> {path}", flush=True)


def fit_multi(models, tgts, cfg, cfg_d2, iters, variant, seed=0, lr=0.04):
    if opt["--cont-from"] and not INIT:
        print("  WARNING: --cont-from without --init-state is ignored", flush=True)
    if opt["--v2-gradcheck"] and not (opt["--cont-from"] and INIT):
        print("  WARNING: --v2-gradcheck needs --cont-from and --init-state; not run", flush=True)
    if opt["--cont-from"] and INIT and seed == SEED0:
        restore_unsaved(models, opt["--cont-from"])
        if opt["--cont-lr"] is not None:
            lr = float(opt["--cont-lr"])
        if opt["--v2-gradcheck"]:
            src = json.loads(Path(opt["--cont-from"]).read_text())
            ref = min(src["fits"], key=lambda q: q["final_img_loss"])["loss_last"]
            v2_gradcheck(models, tgts, cfg, cfg_d2, variant, opt["--v2-gradcheck"], ref)
        return fit_multi_v2(models, tgts, cfg, cfg_d2, iters, variant, seed=seed, lr=lr)
    if "--random-start" in flags and not (INIT and seed == SEED0):
        random_start(models, seed)
    _hold_ff(models)                   # held FF settings at their readbacks before the pre-steer solves for the optics
    if "--no-presteer" not in flags:
        presteer(models)
    return fit_multi_v2(models, tgts, cfg, cfg_d2, iters, variant, seed=seed, lr=lr)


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
    out["v2"] = dict(V2_INFO)
    return out


R.summary = summary

if __name__ == "__main__":
    sys.argv = [R.__file__] + rest
    R.main()
