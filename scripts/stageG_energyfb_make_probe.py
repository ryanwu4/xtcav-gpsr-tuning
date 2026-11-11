"""Stage G energy-reference test (docs/stageG_energy_reference_plan.md, Ryan 11-09): a Bmad probe paired with an
existing one (same rows, knobs, Bmad seeds and cached Impact-T beams), tracked with twobunch-s2e-rl branch
stageG-energyfb's energy_feedback option.

  python scripts/stageG_energyfb_make_probe.py --src s2e_probe_E331_gs --point gs_reset \
      --name s2e_probe_E331_efb_prior --mode cavity --workers 60 [--idx 265 358]
-> data/<name>/{config.yaml, manifest.json, probe.json, l0af_reference.json, beams/}; run with
   scripts/stageG_energyfb_probe_run.sh <name>
--mode none: the same rows without the feedback but with the extra treaty points (the validation's baseline).
ISR fluctuations are off in cavity mode (track's radiation_fluctuations: the wakeless single-particle orbit Bmad
sets the ISR maps up on ends 1.4 % high at BC20 and is lost at Q1EL); --isr-off does the same for the other modes
(the check that ISR does not matter). --single-pass --csr-bins 320 = the stage-1 set-up (11-10), for runs on
Bmad 20261023 (scripts/stageG_campaign_run_cleanenv.sh).
"""
import argparse
import json
import shutil
from pathlib import Path

import yaml

XG = Path(__file__).resolve().parents[1]
DATA = XG / "data"
# feedback points (twobunch_s2e_rl.sim.bmad.FEEDBACK_POINTS), BC14 entrance, the four BC20 sextupoles with movers
# (their first halves: S1EL etc. are lords outside the tracked range, Tao keeps no beam there; #1 exit = centre)
EXTRA_POINTS = ["PR10571", "BX0FBEG", "BC11CBEG", "ENDL2F", "BEGBC14_1", "ENDL3F_2", "S1EL#1", "S2EL#1", "S2ER#1", "S1ER#1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--point", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["cavity", "assert", "none"], required=True)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--idx", type=int, nargs="*", default=None, help="only these rows (validation)")
    ap.add_argument("--isr-off", action="store_true", help="ISR fluctuations off (always on in cavity mode)")
    ap.add_argument("--single-pass", action="store_true", help="no split of the final pass at BEGBC20 (Bmad 20261023 runs)")
    ap.add_argument("--csr-bins", type=int, default=None, help="CSR bin count (default: the lattice's 40)")
    a = ap.parse_args()
    src, dst = DATA / a.src, DATA / a.name
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    probe = json.loads((src / "probe.json").read_text())
    keep = {r["idx"] for r in probe["rows"] if r["point"] == a.point and (a.idx is None or r["idx"] in a.idx)}
    if not keep:
        raise SystemExit("no rows")
    manifest = [r for r in json.loads((src / "manifest.json").read_text()) if r["idx"] in keep]
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(dst), "n_workers": a.workers,
                "treaty_points": list(cfg["treaty_points"]) + [p for p in EXTRA_POINTS if p not in cfg["treaty_points"]]})
    if a.mode != "none":
        cfg["energy_feedback"] = a.mode
    if a.mode == "cavity" or a.isr_off:
        cfg["radiation_fluctuations"] = False
    if a.single_pass:
        cfg["energy_feedback_split"] = False
    if a.csr_bins:
        cfg["csr_n_bin"] = a.csr_bins
    dst.mkdir(parents=True)
    (dst / "config.yaml").write_text(f"# stageG_energyfb_make_probe.py: {a.src} rows of point {a.point}, "
                                     f"energy_feedback {a.mode}, ISR fluctuations {'off' if cfg.get('radiation_fluctuations') is False else 'on'}\n" + yaml.safe_dump(cfg, sort_keys=False))
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (dst / "probe.json").write_text(json.dumps({"points": {a.point: probe["points"][a.point]},
                                                "rows": [r for r in probe["rows"] if r["idx"] in keep],
                                                "paired_with": a.src, "energy_feedback": a.mode}, indent=1))
    shutil.copy(src / "l0af_reference.json", dst / "l0af_reference.json")
    shutil.copytree(src / "beams", dst / "beams")
    print(f"{dst}: {len(manifest)} rows of {a.src}/{a.point}, energy_feedback {a.mode}, {a.workers} workers")


if __name__ == "__main__":
    main()
