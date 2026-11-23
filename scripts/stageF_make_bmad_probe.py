"""Stage F: an S2E (Impact-T + Bmad) probe of fitted E331 states with the Stage F campaign's own physics, for
stageF_score_bmad_probe.py: surrogate vs Bmad at the same machine state (Ryan 11-05). A POINT is a fit JSON + state:
  fitted  the best restart as fitted
  reset   knob pulls, per-run L2 / L1 shifts and scan gains zeroed (session L2 / L1 offsets kept)
Rows: every point at every fitted-window step of the streaked E331 runs, with the physical knobs of the fit model's
own conditioning (ForwardModel.knobs, mapped out of the flow's [0, 1] frame). The rows of one (run, step) share a
linac_id, hence the Tao seed, across points and probes (common random numbers). The config is the Stage F
campaign's (configs/datagen/stageF_2026-11-04.yaml of the stageF_campaign worktree) with only name / output_dir /
n_workers changed; the runner reuses the hand-written manifest. An MFFF-frame fit (Stage G) takes the BC20 block's
config instead (independent L/R sextupoles, beams saved at MFFF and XTCAVF), and its rows carry the campaign knobs:
S*ERkG = S*ELkG + S*ER_dkG and the fit's FF quads / correctors (ForwardModel.ff_values).

  python scripts/stageF_make_bmad_probe.py --name s2e_probe_E331_fc \\
      --point fc results/stageE/fits/E331_F3b_fc.json fitted --point fc_reset results/stageE/fits/E331_F3b_fc.json reset
  then: scripts/stageF_bmad_probe_run.sh s2e_probe_E331_fc
-> data/<name>/{config.yaml, manifest.json, probe.json}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WT = REPO.parent / "twobunch-s2e-rl" / ".worktrees" / "stageF_campaign"
CAMPAIGN_CFG = WT / "configs" / "datagen" / "stageF_2026-11-04.yaml"
BLOCK_CFG = REPO.parent / "twobunch-s2e-rl" / "data" / "bc20_2026-11-05" / "config.yaml"
INJECTOR_KEYS = ("laser_timing_ps", "GUNF:rf_field_scale", "GUNF:theta0_deg", "distgen:t_dist:dists:d2:avg_t:value",
                 "drive_fraction", "distgen:total_charge:value", "L0AF_phase_offset_deg", "SOL10111:solenoid_field_scale",
                 "distgen:r_dist:sigma_xy:value", "distgen:r_dist:truncation_radius:value", "distgen:start:MTE:value",
                 "distgen:t_dist:dists:d1:sigma_t:value", "distgen:t_dist:dists:d2:sigma_t:value")


def reset(m):
    for p in (m.delta_raw, m.l2_shift_deg, m.l1_shift_deg, m.l2_gain_m1, getattr(m, "delta_sess_raw", None),
              getattr(m, "ff_pull", None), getattr(m, "l1_ep_resid_deg", None)):  # episode L1: residuals, drift kept
        if p is not None:
            p.zero_()


def fit_session(fit_json):
    """The session of a single-session fit JSON (fit files before 11-22 do not name it: E331)."""
    d = json.loads(Path(fit_json).read_text())
    ses = d.get("sessions", ["E331"])
    assert len(ses) == 1, f"{fit_json}: a single-session fit is needed, got {ses}"
    return ses[0]


@torch.no_grad()
def point_rows(fit_json, state):
    """[(run, step, scan_deg, {knob: physical})] at the fitted-window steps of the fit's streaked runs."""
    d = json.loads(Path(fit_json).read_text())
    ses = fit_session(fit_json)
    F.configure_from_fit(d)
    _, _, models, _, metas, runs_of = F.make_models([ses], "A", "win", "cpu")
    F.load_state(models, min(d["fits"], key=lambda q: q["final_img_loss"])["state"])
    m, meta = models[0], metas[0]
    if state == "reset":
        reset(m)
    u = m.knobs().double().numpy()
    keys = list(m.s.norm["knob_keys"])
    lo, hi = np.asarray(m.s.norm["knob_low"], float), np.asarray(m.s.norm["knob_high"], float)
    phys = lo + u * (hi - lo)
    spec = {r["run"]: r for r in runs_of[0]}
    ff = dict(zip(m.ff_keys, map(float, m.ff_values()))) if getattr(m, "mfff", False) else None
    return [(q["run"], q["step"], q["scan_deg"], campaign_knobs(dict(zip(keys, map(float, phys[i]))), ff))
            for i, q in enumerate(meta) if not spec[q["run"]]["off_only"] and q["step"] in spec[q["run"]]["window"]]


def campaign_knobs(k, ff):
    """MFFF frame -> the campaign's knobs: right sextupoles from the L/R differences, plus the FF stretch's settings."""
    if ff is None:
        return k
    for i in (1, 2, 3):
        k[f"S{i}ERkG"] = k[f"S{i}ELkG"] + k.pop(f"S{i}ER_dkG")
    return {**k, **ff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--point", nargs=3, action="append", required=True, metavar=("TAG", "FIT_JSON", "STATE"))
    ap.add_argument("--workers", type=int, default=100)
    a = ap.parse_args()
    out = REPO / "data" / a.name
    if (out / "manifest.json").exists():
        sys.exit(f"{out}/manifest.json exists; pick a new --name")
    windows = sorted((r["run"], s) for r in F.SESSIONS["E331"]() if not r["off_only"] for s in r["window"])
    linac_id = {k: j for j, k in enumerate(windows)}
    rows, probe, inj_tags = [], {"points": {}, "rows": []}, {}
    for tag, fit_json, state in a.point:
        assert state in ("fitted", "reset"), state
        probe["points"][tag] = {"fit": str(fit_json), "state": state}
        for run, step, scan, phys in point_rows(fit_json, state):
            inj = {k: phys[k] for k in INJECTOR_KEYS}
            knobs = {k: v for k, v in phys.items() if k not in inj}
            key = json.dumps(inj, sort_keys=True)
            inj_tags.setdefault(key, f"{tag}_i{sum(t.startswith(tag + '_i') for t in inj_tags.values())}")
            rows.append({"idx": len(rows), "block": "crossed", "beam": "impact", "injector_point": inj_tags[key],
                         "injector": inj, "knobs": knobs, "linac_id": linac_id[(run, step)], "linac_region": "probe",
                         "injector_region": "probe", "holdout": False})
            probe["rows"].append({"idx": rows[-1]["idx"], "point": tag, "run": run, "step": step, "scan_deg": scan,
                                  "linac_id": linac_id[(run, step)]})
    mfff = {"ff" in json.loads(Path(f).read_text())["fits"][0] for _, f, _ in a.point}   # MFFF fits save their FF stretch
    assert len(mfff) == 1, "points mix MFFF and XTCAVF frames"
    src = BLOCK_CFG if mfff.pop() else CAMPAIGN_CFG
    cfg = yaml.safe_load(src.read_text())
    cfg.update(name=a.name, output_dir=str(out), n_workers=int(a.workers))
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(f"# stageF_make_bmad_probe.py: {src} with name / output_dir / n_workers "
                                     f"changed; manifest hand-written\n" + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "probe.json").write_text(json.dumps(probe, indent=1))
    print(f"{out}: {len(rows)} rows ({', '.join(f'{t} {sum(r['point'] == t for r in probe['rows'])}' for t in probe['points'])}), "
          f"{len(inj_tags)} Impact-T beams")


if __name__ == "__main__":
    main()
