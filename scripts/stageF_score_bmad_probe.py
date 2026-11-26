"""Stage F: score an S2E probe (stageF_make_bmad_probe.py): surrogate vs Bmad at the same fitted E331 state.
Since 11-22 for the session of the probe's fit: E300 rows carry both streak signs, each quantity is then the mean over the
two images of the row (E331: the one target sign, as before); E300's measured separation is not a fit target and is read
from the tier-0 features (eg_sep_mean_um, mean of both signs), its streak calibration is the dedicated one.

For each probe point (fit JSON + state) the fit's own E331 model is rebuilt (run_stageE_fit.configure_from_fit) with
that state. Each finished row's Bmad XTCAVF beam (all particles; drive = the heavier weight tag) goes through the
SAME back-drift, segment, beam-frame render, row correction, blur and anchoring as the surrogate's beam
(ForwardModel.forward_full with the beam swapped in), at the state's fitted streak and at the nominal streak
(veff_frac 0). Per row, for the target sign: the energy-gated separation [bunch um] of surrogate / Bmad / measured,
image TV vs the real target (surrogate, Bmad) and between them, image x-rms (time axis) of the three, whole and per
energy band ([low-y, high-y] = [witness, drive] in the model frame; stageE_fit_diag.band_xrms), and the
centroid spacing cz_d - cz_w (Bmad h5, surrogate fit beam).

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD/src python scripts/stageF_score_bmad_probe.py s2e_probe_E331_fc [--selftest]
-> data/<probe>/score.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from stageE_fit_diag import band_xrms  # noqa: E402
from stageF_make_bmad_probe import fit_session, reset  # noqa: E402
from twobunch_cnf.properties import inter_bunch  # noqa: E402
from xtcav_gpsr_tuning.convert import cloud_to_beam  # noqa: E402
from xtcav_gpsr_tuning.fit import energy_gated_separation, shift_rows  # noqa: E402
from xtcav_gpsr_tuning.s2e_probe import load_s2e_cloud  # noqa: E402
from xtcav_gpsr_tuning.segment import back_drift  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def xrms(img):
    p = img.sum(-2)                                     # x profile
    x = torch.arange(p.shape[-1], dtype=p.dtype, device=p.device)
    w = p.sum(-1).clamp_min(1e-30)
    c = (p * x).sum(-1) / w
    return torch.sqrt((p * (x - c[..., None]) ** 2).sum(-1) / w)


@torch.no_grad()
def render(m, beam, qd, qw, row):
    """forward_full's image path for an arbitrary beam: (streaked (2,1,ny,nx), off (1,ny,nx), sep (2,1) bunch um)."""
    nd0, m.n = m.n, qd.shape[1]                         # _render splits drive / witness at m.n
    try:
        xy0 = m._frame_xy0(beam, qd, qw)
        tracked = [m._track(beam, s, m.phi * 360.0) for s in (1.0, -1.0, 0.0)]
        raw = [m._render(beam, qd, qw, s, m.phi * 360.0, xy0, out=o) for s, o in zip((1.0, -1.0, 0.0), tracked)]
        sm = float(np.hypot(2.0, float(m.blur_sigma_px()[0, 0]) if m.fit_blur else 0.0))
        q = torch.cat([qd, qw], dim=1)
        sep = torch.stack([energy_gated_separation(o.x, o.y * torch.exp(m.log_nu_y), q, m.n, sm, m.s.grid.pixel_m,
                                                   sep_cal(m))[0] for o in tracked[:2]])
    finally:
        m.n = nd0
    if m.row_center:
        sh = m._row_shifts(raw[2], [row])
        raw = [shift_rows(r, sh) for r in raw]
    outs = [m._anchor(m._blur(r, s)) for r, s in zip(raw, (1.0, -1.0, 0.0))]
    return torch.stack(outs[:2]), outs[2], sep


def sep_cal(m):
    """Screen um per bunch um of the session's streak calibration (the separation's unit conversion)."""
    return F.E331_CAL_SCALED if getattr(m, "session", "E331") == "E331" else F.CAL_DEDICATED


def bmad_beam(m, h5):
    cloud, w, nd = load_s2e_cloud(h5)
    dev = m.base.device
    c = torch.as_tensor(cloud, dtype=torch.float64, device=dev).unsqueeze(0)
    q = torch.as_tensor(w, dtype=torch.float64, device=dev).unsqueeze(0)
    beam = back_drift(cloud_to_beam(c, m.E_ref, q, device=dev), m.handoff_back_drift_m)
    sp = float(np.average(cloud[:nd, 2], weights=w[:nd]) - np.average(cloud[nd:, 2], weights=w[nd:]))
    return beam, q[:, :nd], q[:, nd:], sp


@torch.no_grad()
def cnf_spacing(m, row):
    k = m.knobs()[[row]].float()
    fl = m.s.flow
    lat = lambda j: {} if m.latent_mode is None else {"s": fl.latent_prior_params(k, j)[0]}      # {}: a flow without a beam latent
    dr, wi = (fl.sample_bunch(k, j, m.n, z=z.to(k), **lat(j)) for j, z in ((0, m.zd), (1, m.zw)))
    return float(inter_bunch(dr.double(), wi.double())["bunch_spacing"][0])


def build(fit_json, state, device):
    d = json.loads(Path(fit_json).read_text())
    F.configure_from_fit(d)
    ses = fit_session(fit_json)
    _, _, models, tgts, metas, runs_of = F.make_models([ses], "A", "win", device)
    F.load_state(models, min(d["fits"], key=lambda q: q["final_img_loss"])["state"])
    m = models[0]
    if state == "reset":
        with torch.no_grad():
            reset(m)
    rows = {(q["run"], q["step"]): dict(q) for q in d["score_full"]["rows"] if q["session"] == ses}
    if ses == "E300":                                   # measured separation from the tier-0 features, not a fit target
        feats = {r["run"]: np.load(Path(F.SEP_FEATURES.format(r["dataset"])).with_name("features.npz")) for r in runs_of[0]}
        for (run, step), q in rows.items():
            v = feats[run]["eg_sep_mean_um"][feats[run]["step"] == step + 1]
            q["sep_meas_um"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return m, tgts[0], {(q["run"], q["step"]): i for i, q in enumerate(metas[0])}, rows


def _mean(v):
    """Mean over the row's target images: of floats, or elementwise of [witness, drive] lists (NaN-aware)."""
    if isinstance(v[0], (list, tuple)):
        a = np.array(v, float)
        return [float(np.nanmean(a[:, k])) if np.isfinite(a[:, k]).any() else float("nan") for k in range(a.shape[1])]
    return float(np.mean(v))


@torch.no_grad()
def score_row(m, t, i, h5, meas_sep):
    slots = [s for s in (0, 1) if float(t["images"][s, i].sum()) > 0]         # E331: one target sign; E300: both
    real = [t["images"][s, i] for s in slots]
    beam, qd, qw, sp_b = bmad_beam(m, h5)
    rec = {"slot": slots[0], "slots": slots, "sep_meas_um": meas_sep, "spacing_bmad_um": 1e6 * sp_b,
           "spacing_cnf_um": 1e6 * cnf_spacing(m, i), "q_drive_nC": float(qd.sum() * 1e9), "q_witness_nC": float(qw.sum() * 1e9),
           "xrms_real": _mean([float(xrms(r)) for r in real]), "band_xrms_real": _mean([band_xrms(r.cpu()) for r in real])}
    v0 = m.veff_frac.detach().clone() if getattr(m, "veff_frac", None) is not None else None
    for tag in ("fit", "nom"):
        if tag == "nom" and v0 is not None:
            m.veff_frac.zero_()
        ci, _, _, cs = m.forward_full(rows=[i], sep_cal_scaled=sep_cal(m))
        bi, _, bs = render(m, beam, qd, qw, i)
        c, b = [ci[s, 0] for s in slots], [bi[s, 0] for s in slots]
        rec.update({f"sep_cnf_{tag}": _mean([float(cs[s, 0]) for s in slots]), f"sep_bmad_{tag}": _mean([float(bs[s, 0]) for s in slots]),
                    f"tv_cnf_{tag}": _mean([float((x - r).abs().sum()) for x, r in zip(c, real)]),
                    f"tv_bmad_{tag}": _mean([float((x - r).abs().sum()) for x, r in zip(b, real)]),
                    f"tv_cnf_bmad_{tag}": _mean([float((x - y).abs().sum()) for x, y in zip(c, b)]),
                    f"xrms_cnf_{tag}": _mean([float(xrms(x)) for x in c]), f"xrms_bmad_{tag}": _mean([float(xrms(x)) for x in b]),
                    f"band_xrms_cnf_{tag}": _mean([band_xrms(x.cpu()) for x in c]),
                    f"band_xrms_bmad_{tag}": _mean([band_xrms(x.cpu()) for x in b])})
    if v0 is not None:
        m.veff_frac.copy_(v0)
    return rec


@torch.no_grad()
def selftest(device, fit=REPO / "results/stageE/fits/E331_F3b_fc.json"):
    """render() on the surrogate's own beam must reproduce forward_full exactly."""
    m, t, pos, _ = build(fit, "fitted", device)
    i = next(iter(pos.values()))
    a, _, off, sep = m.forward_full(rows=[i], sep_cal_scaled=sep_cal(m))
    beam, qd, qw = m._beam(m.knobs()[[i]], [i])
    b, off_b, sep_b = render(m, beam, qd, qw, i)
    print(f"selftest: max |img diff| {float((a - b).abs().max()):.2e} (img max {float(a.max()):.2e}), "
          f"off {float((off - off_b).abs().max()):.2e}, sep {float((sep - sep_b).abs().max()):.2e} um")


def nanmed(v):
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else None


def summary(recs):
    def med(f):
        return nanmed([f(r) for r in recs])
    return {"n": len(recs),
            **{f"sep_{w}_over_meas_{tag}": med(lambda r, w=w, tag=tag: r[f"sep_{w}_{tag}"] / r["sep_meas_um"])
               for w in ("cnf", "bmad") for tag in ("fit", "nom")},
            **{f"sep_cnf_over_bmad_{tag}": med(lambda r, tag=tag: r[f"sep_cnf_{tag}"] / r[f"sep_bmad_{tag}"]) for tag in ("fit", "nom")},
            **{f"{k}_{tag}": med(lambda r, k=k, tag=tag: r[f"{k}_{tag}"]) for k in ("tv_cnf", "tv_bmad", "tv_cnf_bmad")
               for tag in ("fit", "nom")},
            **{f"xrms_{w}_over_real_{tag}": med(lambda r, w=w, tag=tag: r[f"xrms_{w}_{tag}"] / r["xrms_real"])
               for w in ("cnf", "bmad") for tag in ("fit", "nom")},
            **{f"band{b}_xrms_{w}_over_real_{tag}": nanmed([r[f"band_xrms_{w}_{tag}"][b] / r["band_xrms_real"][b] for r in recs])
               for b in (0, 1) for w in ("cnf", "bmad") for tag in ("fit", "nom")},
            "spacing_cnf_over_bmad": med(lambda r: r["spacing_cnf_um"] / r["spacing_bmad_um"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", nargs="?", const="results/stageE/fits/E331_F3b_fc.json", default=None,
                    metavar="FIT_JSON", help="check render() against forward_full on a fit's own beam")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.device, REPO / a.selftest)
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    out = {"probe": a.probe, "points": probe["points"], "rows": [], "summary": {}}
    for tag, pt in probe["points"].items():
        m, t, pos, fit_rows = build(pt["fit"], pt["state"], a.device)
        recs, missing = [], 0
        for r in (q for q in probe["rows"] if q["point"] == tag):
            h5, js = pdir / f"sample_{r['idx']:05d}_XTCAVF.h5", pdir / f"sample_{r['idx']:05d}.json"
            ok = js.exists() and json.loads(js.read_text()).get("success", False) and h5.exists()
            meas = fit_rows[(r["run"], r["step"])]["sep_meas_um"]
            if not ok or (m.session == "E331" and not meas > 0):       # E300: a row without a measured separation still scores
                missing += 1
                continue
            rec = {**r, **score_row(m, t, pos[(r["run"], r["step"])], h5, meas)}
            recs.append(rec)
        out["rows"] += recs
        out["summary"][tag] = {"all": {**summary(recs), "missing": missing},
                               "runs": {u: summary([x for x in recs if x["run"] == u]) for u in dict.fromkeys(x["run"] for x in recs)}}
        s = out["summary"][tag]["all"]
        print(f"{tag} ({pt['state']}, {s['n']} rows, {missing} missing):", json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                                                     for k, v in s.items()}), flush=True)
        del m
        torch.cuda.empty_cache()
    (pdir / "score.json").write_text(json.dumps(out, indent=1))
    print(f"-> {pdir / 'score.json'}")


if __name__ == "__main__":
    main()
