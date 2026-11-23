"""Bmad probe of fitted states of one session (E331, or E300 since 11-22) in the energy-feedback frame: as stageF_make_bmad_probe.py (same points, rows and
common random numbers per (run, step)), but with the stage-2 batches' set-up and row format (Bmad 20261023 clean env,
cavity feedback on the design reference, single pass, 320 CSR bins; 13 injector inputs, 22 linac / BC20 inputs incl. the
BC14 / BC20 setpoint offsets, right sextupoles as their own strengths, and the 7 FF settings of the fit).

A POINT is a fit JSON + state (fitted | reset: input pulls, per-run L2 / L1 shifts and scan gains zeroed; session
offsets kept). Every point at every fitted-window step of the 12 streaked E331 runs (237 steps).

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff python scripts/stageG_efb_make_probe.py \\
      --name s2e_efb_probe_E331_x --point fit results/stageE/fits/X.json fitted --point prior results/stageE/fits/X.json reset
  then: scripts/stageG_campaign_run_cleanenv.sh s2e_efb_probe_E331_x ; scripts/stageF_score_bmad_probe.py s2e_efb_probe_E331_x
-> data/<name>/{config.yaml, manifest.json, probe.json, l0af_reference.json, beams/}
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from stageF_make_bmad_probe import fit_session, point_rows  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TB = REPO.parent / "twobunch-s2e-rl"
BATCH = TB / "data" / "energyfb_stage2c_2026-11-12"          # set-up and row format of the stage-2 batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--point", nargs=3, action="append", required=True, metavar=("TAG", "FIT_JSON", "STATE"))
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--every", type=int, default=1, help="every N-th window step of each run (default: all 237)")
    ap.add_argument("--dry-run", action="store_true", help="print the first row and the counts, write nothing")
    a = ap.parse_args()
    out = REPO / "data" / a.name
    if out.exists() and not a.dry_run:
        sys.exit(f"{out} exists; pick a new --name")
    template = json.loads((BATCH / "manifest.json").read_text())[0]
    ikeys, lkeys = list(template["injector"]), list(template["knobs"])
    ses = {fit_session(f) for _, f, _ in a.point}
    assert len(ses) == 1, f"the points mix sessions: {ses}"
    F.configure_from_fit(json.loads(Path(a.point[0][1]).read_text()))      # the fit's own windows (E300: its window file)
    windows = sorted((r["run"], s) for r in F.SESSIONS[ses.pop()]() if not r["off_only"] for s in r["window"])
    linac_id = {k: j for j, k in enumerate(windows)}
    rows, probe, inj_tags = [], {"points": {}, "rows": []}, {}
    for tag, fit_json, state in a.point:
        assert state in ("fitted", "reset"), state
        probe["points"][tag] = {"fit": str(fit_json), "state": state}
        seen = {}
        for run, step, scan, phys in point_rows(fit_json, state):
            seen[run] = seen.get(run, -1) + 1
            if seen[run] % a.every:
                continue
            missing = [k for k in ikeys + lkeys if k not in phys]
            assert not missing, f"{fit_json}: not an energy-feedback-frame MFFF fit (no {missing})"
            inj = {k: phys[k] for k in ikeys}
            key = json.dumps(inj, sort_keys=True)
            inj_tags.setdefault(key, f"{tag}_i{sum(t.startswith(tag + '_i') for t in inj_tags.values())}")
            rows.append({"idx": len(rows), "block": "jacobian", "beam": "impact", "injector_point": inj_tags[key],
                         "injector": inj, "knobs": {k: phys[k] for k in lkeys}, "linac_id": linac_id[(run, step)],
                         "linac_region": "probe", "injector_region": "probe", "holdout": True})
            probe["rows"].append({"idx": rows[-1]["idx"], "point": tag, "run": run, "step": step, "scan_deg": scan,
                                  "linac_id": linac_id[(run, step)]})
    print(f"{out}: {len(rows)} rows ({', '.join(f'{t} {sum(r['point'] == t for r in probe['rows'])}' for t in probe['points'])}), "
          f"{len(inj_tags)} Impact-T beams, {a.workers} workers")
    if a.dry_run:
        print(json.dumps(rows[0], indent=1))
        return
    cfg = yaml.safe_load((BATCH / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": int(a.workers)})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        f"# stageG_efb_make_probe.py (xtcav-gpsr-tuning): Bmad probe of fitted E331 states; set-up of {BATCH.name} with name /\n"
        "# output_dir / n_workers changed; hand-written manifest; run on the clean env (scripts/stageG_campaign_run_cleanenv.sh)\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "probe.json").write_text(json.dumps(probe, indent=1))
    (out / "l0af_reference.json").write_text((BATCH / "l0af_reference.json").read_text())
    (out / "beams").mkdir()


if __name__ == "__main__":
    main()
