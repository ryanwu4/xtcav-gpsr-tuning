"""CSR convergence test (Ryan 11-10): two E331 prior-state scan steps (16021 step 44 = mid-scan, 16024 step 33 =
strongly compressed at BC14) in the production set-up (as the pilot: Bmad 20261023, cavity feedback on the design
reference, single pass, L0B -13 deg, movers 0), at several macroparticle counts and 1-D CSR bin counts:
    n50k_b40 (the production setting), n50k_b160, n100k_b40, n1e6_b40, n1e6_b160, n1e6_b320
  python scripts/stageG_csr_convergence_make.py      -> data/s2e_csrconv_<variant>/ (variants of one particle count
                                                        share one beams/ folder through a symlink)
Beams: scripts/stageG_csr_convergence_beams.py <variant>; rows: scripts/stageG_probe_run_bmad20261023.sh (set
TWOBUNCH_BMAD_THREADS for the 1e6 rows)."""
import json
import shutil
from pathlib import Path

import yaml

XG = Path(__file__).resolve().parents[1]
DATA = XG / "data"
PILOT, PRIOR = DATA / "s2e_pilot_2026-11-10", DATA / "s2e_efb4_E331_prior"
ROWS = (249, 296)
VARIANTS = {"n50k_b40": (50_000, 40), "n50k_b160": (50_000, 160), "n100k_b40": (100_000, 40),
            "n1e6_b40": (1_000_000, 40), "n1e6_b160": (1_000_000, 160), "n1e6_b320": (1_000_000, 320)}

base = json.loads((PILOT / "pilot.json").read_text())["base_knobs"]
rows = []
for r in json.loads((PRIOR / "manifest.json").read_text()):
    if r["idx"] in ROWS:
        rows.append({**r, "block": "csrconv", "knobs": {**base, "L1PhaseSet": r["knobs"]["L1PhaseSet"], "L2PhaseSet": r["knobs"]["L2PhaseSet"]},
                     "linac_region": "csrconv", "injector_region": "csrconv"})
cfg0 = yaml.safe_load((PILOT / "config.yaml").read_text())
first = {}
for name, (n, bins) in VARIANTS.items():
    dst = DATA / f"s2e_csrconv_{name}"
    if dst.exists():
        print(dst.name, "exists, left alone"); continue
    dst.mkdir()
    cfg = {**cfg0, "name": dst.name, "output_dir": str(dst), "n_workers": 2, "csr_n_bin": bins,
           "injector": {**cfg0["injector"], "n_particles": n}}
    (dst / "config.yaml").write_text(f"# stageG_csr_convergence_make.py: {n} macroparticles, {bins} CSR bins\n" + yaml.safe_dump(cfg, sort_keys=False))
    (dst / "manifest.json").write_text(json.dumps(rows, indent=1))
    shutil.copy(PILOT / "l0af_reference.json", dst / "l0af_reference.json")
    if n in first:
        (dst / "beams").symlink_to(first[n] / "beams")
    else:
        first[n] = dst
        if n == 50_000:
            shutil.copytree(PRIOR / "beams", dst / "beams")
        else:
            (dst / "beams").mkdir()
    print(dst.name, n, bins)
