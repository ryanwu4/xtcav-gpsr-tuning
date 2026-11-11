"""Stage 1 of the re-track in the energy-feedback frame (Ryan 11-10: a fast staged proof of concept, done by noon
11-11 for him to evaluate before broader generation). Bmad only: every row reuses one of Stage F's cached Impact-T
beams (twobunch-s2e-rl data/stageF_2026-11-04/beams) and draws all linac / BC20 knobs fresh in the new box
(twobunch-s2e-rl sweep set xtcav25_l0b25) by Latin hypercube, in sub-blocks:
  L1 / L2 phase        50 % the region of the measured E331 / E300 scans (L1 -26 .. -19.5, L2 -45 .. -32 deg, the
                       11-10 pilot's match), 50 % the whole box (L1 -27.5 .. -16.5, L2 -52 .. -26 deg)
  sextupole strengths  80 % the measured region (S1EL 1000 .. 1700, S2EL -3600 .. -2800, S3EL -1300 .. -1000 kG),
                       20 % the whole range; right side = left + U(-300, 300) kG
  movers               70 % within +-1 mm, 30 % within +-2 mm, about zero
  whole range          L0B phase -17 .. -10 deg, BC14 / BC20 energy setpoints +-22.5 / +-30 MeV, launch quads
                       +-12 % about the 04-15 readbacks, Q6E -149 .. -141 kG
  fixed                FF quads and correctors at the E331 prior values; the old energy offsets are not used
Injector points: the 405 training points (region and full-box draws alike) for 90 % of the rows, the 45 held-out
test points for 10 % (rows flagged holdout).

  python scripts/stageG_stage1_make.py --n 2880 --csr-bins 160 [--name energyfb_stage1_2026-11-10]
-> twobunch-s2e-rl/data/<name>/{config.yaml, manifest.json, stage1.json, l0af_reference.json, beams/ (links)};
   run with scripts/stageG_probe_run_bmad20261023.sh <absolute dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

XG = Path(__file__).resolve().parents[1]
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
SRC = TB / "data" / "stageF_2026-11-04"
PILOT = XG / "data" / "s2e_pilot_2026-11-10"
sys.path.insert(0, str(TB / ".worktrees" / "stageG_energyfb" / "src"))
from twobunch_s2e_rl.datagen.sweep_params import resolve_sweep_set  # noqa: E402

KEYS, LO, HI, BASE = resolve_sweep_set("xtcav25_l0b25")
BOX = {k: (a, b) for k, a, b in zip(KEYS, LO, HI)}
WORK = {"L1PhaseSet": (-26.0, -19.5), "L2PhaseSet": (-45.0, -32.0)}
MEAS = {"S1ELkG": (1000.0, 1700.0), "S2ELkG": (-3600.0, -2800.0), "S3ELkG": (-1300.0, -1000.0)}
MOVERS = [k for k in KEYS if k.endswith(("_xOffset", "_yOffset"))]
WHOLE = ["L0BPhaseSet", "BC14EnergyOffset", "BC20EnergyOffset", "Q19851kG", "Q19871kG", "Q6EkG"]
FF = ("Q5FFkG", "Q4FFkG", "Q3FFkG", "XC1FFkG", "YC1FFkG", "YC2FFkG", "XC3FFkG")


def draw(n, work, measured, core, seed):
    """n rows of linac / BC20 knobs: one LHS over 2 phases + 3 strengths + 3 asymmetries + 8 movers + the 6 whole-range knobs."""
    u = qmc.LatinHypercube(d=2 + 3 + 3 + len(MOVERS) + len(WHOLE), seed=seed).random(n)
    rows = []
    for v in u:
        r, j = {}, 0
        for k in ("L1PhaseSet", "L2PhaseSet"):
            lo, hi = WORK[k] if work else BOX[k]
            r[k] = lo + v[j] * (hi - lo); j += 1
        for k in ("S1ELkG", "S2ELkG", "S3ELkG"):
            lo, hi = MEAS[k] if measured else BOX[k]
            r[k] = lo + v[j] * (hi - lo); j += 1
        for k in ("S1", "S2", "S3"):
            r[f"{k}ERkG"] = r[f"{k}ELkG"] + (2 * v[j] - 1) * 300.0; j += 1
        half = 1.0e-3 if core else 2.0e-3
        for k in MOVERS:
            r[k] = (2 * v[j] - 1) * half; j += 1
        for k in WHOLE:
            lo, hi = BOX[k]
            r[k] = lo + v[j] * (hi - lo); j += 1
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2880)
    ap.add_argument("--csr-bins", type=int, required=True)
    ap.add_argument("--name", default="energyfb_stage1_2026-11-10")
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--workers", type=int, default=60)
    a = ap.parse_args()
    out = TB / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists")
    rng = np.random.default_rng(a.seed)
    src = json.loads((SRC / "manifest.json").read_text())
    pts = {}
    for r in src:
        if r["beam"] == "impact" and r["injector_region"] in ("region", "full"):
            pts.setdefault(r["injector_point"], (r["injector"], r["injector_region"], bool(r["holdout"])))
    train = [k for k, v in pts.items() if not v[2]]; test = [k for k, v in pts.items() if v[2]]
    n_test = int(round(0.10 * a.n))
    pick = list(rng.choice(test, size=n_test)) + list(rng.choice(train, size=a.n - n_test))
    groups, bc = [], []
    for work, nw in ((True, a.n // 2), (False, a.n - a.n // 2)):
        for meas, nm in ((True, int(round(0.8 * nw))), (False, nw - int(round(0.8 * nw)))):
            nc = int(round(0.7 * nm))
            groups += [(work, meas, True, nc), (work, meas, False, nm - nc)]
    for i, (work, meas, core, m) in enumerate(groups):
        bc += [dict(d, _tags={"phase_region": "measured_scans" if work else "box", "sextupole_region": "measured" if meas else "box",
                              "mover_range": "1mm" if core else "2mm"}) for d in draw(m, work, meas, core, a.seed + 1 + i)]
    order = rng.permutation(a.n)
    prior = json.loads((PILOT / "pilot.json").read_text())["base_knobs"]
    fixed = {k: prior[k] for k in FF}
    rows, meta = [], []
    for idx, (pt, oi) in enumerate(zip(pick, order)):
        d = dict(bc[oi]); tags = d.pop("_tags")
        inj, region, hold = pts[pt]
        rows.append({"idx": idx, "block": "stage1", "beam": "impact", "injector_point": pt, "injector": inj,
                     "knobs": {**fixed, **d}, "linac_id": idx, "linac_region": tags["phase_region"], "injector_region": region,
                     "holdout": hold, **tags})
        meta.append({"idx": idx, "injector_point": pt, "injector_region": region, "holdout": hold, **tags})
    cfg = yaml.safe_load((PILOT / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": a.workers, "csr_n_bin": a.csr_bins,
                "sweep_set": "xtcav25_l0b25_inj13f", "linac_sweep_set": "xtcav25_l0b25", "injector_sweep_set": "inj13f"})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        "# stageG_stage1_make.py (xtcav-gpsr-tuning): stage 1 of the re-track in the energy-feedback frame; cavity feedback on\n"
        "# the design reference, single pass, ISR fluctuations off; hand-written manifest on Stage F's cached Impact-T beams;\n"
        "# run on Bmad 20261023 (xtcav-gpsr-tuning scripts/stageG_probe_run_bmad20261023.sh)\n" + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "stage1.json").write_text(json.dumps({"box": BOX, "centre": BASE, "measured_scan_region": WORK, "measured_sextupoles": MEAS,
                                                  "fixed": fixed, "seed": a.seed, "rows": meta}, indent=1))
    (out / "l0af_reference.json").write_text((SRC / "l0af_reference.json").read_text())
    (out / "beams").mkdir()
    n_link = 0
    for d in sorted((SRC / "beams").iterdir()):
        if d.is_dir():
            (out / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True); n_link += 1
    print(f"{out}: {len(rows)} rows ({sum(r['holdout'] for r in rows)} on held-out injector points), "
          f"{len(set(pick))} injector points, {n_link} beam folders linked, {a.csr_bins} CSR bins")
    for k in ("L1PhaseSet", "L2PhaseSet", "S1ELkG", "S1ERkG", "S2EL_xOffset", "BC14EnergyOffset", "BC20EnergyOffset", "L0BPhaseSet", "Q19851kG"):
        v = np.array([r["knobs"][k] for r in rows]); print(f"  {k:18s} [{v.min():11.5g}, {v.max():11.5g}] median {np.median(v):11.5g}")


if __name__ == "__main__":
    main()
