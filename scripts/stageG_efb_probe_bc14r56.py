"""Bmad sensitivity probe: rows of an existing probe re-run on a lattice with a larger BC14 R56
(scripts/stageG_campaign_run_cleanenv_bc14r56.sh), with L2 re-phased so that the motion in z through BC14 stays the same.

Why (docs/stageG_log.md 11-18 06:20, 06:50): at the DAQ-anchor L1 the model has the measured shape of the longitudinal
phase space but 1.3x its energy extent; the spacing change in BC14 is R56 x (energy difference) / E, so a machine with
R56 / E 30 % larger needs 30 % less chirp for the same compression.

L2 phase per row (the split topology's L2PhaseSet is the vector-sum phase, so the L2 chirp goes as tan(phase)):
  tan(phase') = (tan(phase) + T0) / FACTOR - T0,   T0 = 11 MeV / 215 MeV
(the 11 MeV energy difference the bunches bring from BC11 is not L2's; 215 MeV = the L2 part per unit tan(phase) at the
control fit: 104 MeV at -35.5 deg). Everything else in the rows is unchanged; the source probe's Impact-T beams are reused.

  python scripts/stageG_efb_probe_bc14r56.py --src s2e_efb_probe_E331_under_start --name s2e_efb_probe_E331_under_start_r56x1p3 \\
      --factor 1.30 --runs 16023 16034 16021 16032
  then: scripts/stageG_campaign_run_cleanenv_bc14r56.sh <name> ; scripts/stageF_score_bmad_probe.py <name>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
T0 = 11.0 / 215.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--factor", type=float, required=True)
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=56)
    a = ap.parse_args()
    src, out = REPO / "data" / a.src, REPO / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists; pick a new --name")
    man = json.loads((src / "manifest.json").read_text())
    probe = json.loads((src / "probe.json").read_text())
    keep = [r for r in probe["rows"] if a.runs is None or r["run"] in a.runs]
    rows, prows = [], []
    for r in keep:
        m = json.loads(json.dumps(man[r["idx"]]))
        assert m["idx"] == r["idx"]
        p = float(m["knobs"]["L2PhaseSet"])
        m["knobs"]["L2PhaseSet"] = float(-np.degrees(np.arctan((np.tan(np.radians(-p)) + T0) / a.factor - T0)))
        m["idx"] = len(rows)
        rows.append(m)
        prows.append({**r, "idx": m["idx"], "src_idx": r["idx"], "l2_src_deg": p})
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": int(a.workers)})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        f"# stageG_efb_probe_bc14r56.py: rows of {a.src} with L2 re-phased for a BC14 R56 x {a.factor} lattice;\n"
        "# run with scripts/stageG_campaign_run_cleanenv_bc14r56.sh (sensitivity-test lattice), not the production runner\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "probe.json").write_text(json.dumps({**probe, "rows": prows, "bc14_r56_factor": a.factor, "src": a.src}, indent=1))
    (out / "l0af_reference.json").write_text((src / "l0af_reference.json").read_text())
    shutil.copytree(src / "beams", out / "beams")
    l2 = [(q["l2_src_deg"], m["knobs"]["L2PhaseSet"]) for q, m in zip(prows, rows)]
    print(f"{out}: {len(rows)} rows; L2 {min(x for x, _ in l2):.2f} .. {max(x for x, _ in l2):.2f} deg -> "
          f"{min(y for _, y in l2):.2f} .. {max(y for _, y in l2):.2f} deg; beams copied: {len(list((out / 'beams').iterdir()))}")


if __name__ == "__main__":
    main()
