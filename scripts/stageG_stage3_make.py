"""Retrain batch (plan step 5; docs/retrain_plan_1211.md, approved by Ryan 12-12): Bmad rows in the 39-input frame
xtcav29_l0b25_inj13f (twobunch-s2e-rl branch stageG-retrain3) = the 35 inputs of the energy-feedback frame + the BC20
quads Q1E and Q3E with left and right separate, the four horizontal mover offsets widened. Bmad only: every row reuses
a cached Impact-T beam of Stage F or stage 2 (no new injector runs). Set-up as stage 2 (cavity feedback on the design
reference, single pass, 320 CSR bins, 1-D CSR).

Per row (stage 1's sub-blocks for the rest):
  L1 / L2 phase        50 % the measured scans' region (L2 -47 .. -34 deg as stage 2), 50 % the whole box
  sextupole strengths  80 % the measured region, 20 % the whole range; right = left + U(-300, 300) kG
  whole range          L0B phase, BC14 / BC20 energy setpoints, launch quads, Q6E
  vertical offsets     70 % within +-1 mm, 30 % within +-2 mm (as before)
  horizontal offsets   50 % about the fitted working region (one of the fitted states below + N(0, 1 mm) each, clipped
                       to the frame), 50 % uniform over the frame (S1EL_x sat on the old +-2 mm edge in every fit)
  BC20 quads           Q1EL, Q1ER, Q3EL, Q3ER each uniform over the frame (about the 12-03 / 12-04 readbacks), sides
                       independent
  fixed                FF quads and correctors at the E331 prior values (as stage 1)
Injector points: Stage F's and stage 2's cached points, half "region" (the operating region), half "full" (whole box);
rows on held-out injector points (Stage F test points, stage 2 held-out points) are flagged holdout (about 10 %).
Paired rows: --pair-frac of the rows re-run with the golden injector at the same settings (the trainer's paired loss).

  python scripts/stageG_stage3_make.py --name retrain3_test_2026-12-12 --n 26 --pair-frac 0.22 --seed 20261212
-> twobunch-s2e-rl/data/<name>/{config.yaml, manifest.json, stage3.json, l0af_reference.json, beams/ (links)};
   run with scripts/stageG_campaign_run_retrain3.sh <absolute dir>"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageG_stage1_make as S1  # noqa: E402  (its sweep-set import points at stageG_energyfb; only its constants are used)

TB = S1.TB
WT = TB / ".worktrees" / "stageG_retrain3" / "src"
sys.path.insert(0, str(WT))
for m in [k for k in sys.modules if k.startswith("twobunch_s2e_rl")]:     # the retrain branch's sweep sets, not energyfb's
    del sys.modules[m]
from twobunch_s2e_rl.datagen.sweep_params import injector_golden, resolve_sweep_set  # noqa: E402

FRAME, LINAC = "xtcav29_l0b25_inj13f", "xtcav29_l0b25"
KEYS, LO, HI, BASE = resolve_sweep_set(LINAC)
BOX = {k: (a, b) for k, a, b in zip(KEYS, LO, HI)}
assert BOX["S1EL_xOffset"][1] > 0.002 and "Q3ELkG" in BOX, "not the retrain frame (stageG-retrain3 worktree)"
STAGE2 = [TB / "data" / f"energyfb_stage2{b}_2026-11-12" for b in "abc"]
WORK = {"L1PhaseSet": (-26.0, -19.5), "L2PhaseSet": (-47.0, -34.0)}          # stage 2's scan region
MEAS = S1.MEAS
XOFF = ["S1EL_xOffset", "S2EL_xOffset", "S2ER_xOffset", "S1ER_xOffset"]
YOFF = ["S1EL_yOffset", "S2EL_yOffset", "S2ER_yOffset", "S1ER_yOffset"]
QUADS = ["Q1ELkG", "Q1ERkG", "Q3ELkG", "Q3ERkG"]
WHOLE = ["L0BPhaseSet", "BC14EnergyOffset", "BC20EnergyOffset", "Q19851kG", "Q19871kG", "Q6EkG"]
# fitted horizontal offsets [mm] (S1EL_x, S2EL_x, S2ER_x, S1ER_x): controls, packages C / D-prime, wider movers, step 4
FITTED_X = [(-1.400, -0.606, -0.204, +0.867), (-1.400, -0.278, +0.074, +0.583), (-1.400, -0.498, -0.004, +0.952),
            (-1.400, -0.532, -0.045, +0.907), (-2.000, -0.698, -0.226, +0.645), (-2.000, -0.471, -0.046, +0.366),
            (-2.000, -0.721, -0.216, +0.671)]


def draw(n, work, meas, ycore, xwork, rng, seed):
    """n rows of linac / BC20 knobs in the retrain frame (LHS for the uniform parts)."""
    d = 2 + 3 + 3 + len(YOFF) + len(XOFF) + len(QUADS) + len(WHOLE)
    u = qmc.LatinHypercube(d=d, seed=seed).random(n)
    rows = []
    for v in u:
        r, j = {}, 0
        for k in ("L1PhaseSet", "L2PhaseSet"):
            lo, hi = WORK[k] if work else BOX[k]
            r[k] = lo + v[j] * (hi - lo); j += 1
        for k in ("S1ELkG", "S2ELkG", "S3ELkG"):
            lo, hi = MEAS[k] if meas else BOX[k]
            r[k] = lo + v[j] * (hi - lo); j += 1
        for k in ("S1", "S2", "S3"):
            r[f"{k}ERkG"] = r[f"{k}ELkG"] + (2 * v[j] - 1) * 300.0; j += 1
        half = 1.0e-3 if ycore else 2.0e-3
        for k in YOFF:
            r[k] = (2 * v[j] - 1) * half; j += 1
        c = FITTED_X[rng.integers(len(FITTED_X))]
        for k, c0 in zip(XOFF, c):
            lo, hi = BOX[k]
            r[k] = float(np.clip(c0 * 1e-3 + rng.normal(0.0, 1.0e-3), lo, hi)) if xwork else lo + v[j] * (hi - lo)
            j += 1
        for k in QUADS + WHOLE:
            lo, hi = BOX[k]
            r[k] = lo + v[j] * (hi - lo); j += 1
        rows.append(r)
    return rows


def injector_points():
    """{point: (injector settings, region, holdout)} of Stage F's and stage 2's cached Impact-T points."""
    pts = {}
    for camp in [S1.SRC] + STAGE2:
        for r in json.loads((camp / "manifest.json").read_text()):
            if r["beam"] == "impact" and r["injector_region"] in ("region", "full"):
                pts.setdefault(r["injector_point"], (r["injector"], r["injector_region"], bool(r["holdout"])))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, required=True, help="rows before the paired golden rows")
    ap.add_argument("--pair-frac", type=float, default=0.22)
    ap.add_argument("--holdout-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=120)
    a = ap.parse_args()
    out = TB / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists")
    rng = np.random.default_rng(a.seed)
    pts = injector_points()
    by = {(reg, hold): [p for p, (_, r_, h) in pts.items() if r_ == reg and h == hold] for reg in ("region", "full") for hold in (False, True)}
    n_hold = int(round(a.holdout_frac * a.n))
    pick = []
    for hold, m in ((True, n_hold), (False, a.n - n_hold)):
        for reg, mm in (("region", m // 2), ("full", m - m // 2)):
            pick += list(rng.choice(by[reg, hold], size=mm))
    groups, bc = [], []
    for work, nw in ((True, a.n // 2), (False, a.n - a.n // 2)):
        for meas, nm in ((True, int(round(0.8 * nw))), (False, nw - int(round(0.8 * nw)))):
            ny = int(round(0.7 * nm))
            for ycore, mk in ((True, ny), (False, nm - ny)):
                nx = mk // 2
                groups += [(work, meas, ycore, True, nx), (work, meas, ycore, False, mk - nx)]
    for i, (work, meas, ycore, xwork, m) in enumerate(groups):
        if m:
            bc += [dict(d, _tags={"phase_region": "measured_scans" if work else "box", "sextupole_region": "measured" if meas else "box",
                                  "mover_range": "1mm" if ycore else "2mm", "x_offsets": "working_region" if xwork else "uniform"})
                   for d in draw(m, work, meas, ycore, xwork, rng, a.seed + 1 + i)]
    order = rng.permutation(a.n)
    fixed = json.loads((TB / "data" / "energyfb_stage1_2026-11-10" / "stage1.json").read_text())["fixed"]
    golden = injector_golden(resolve_sweep_set("inj13f")[0])
    rows = []
    for lid, (pt, oi) in enumerate(zip(pick, order)):
        d = dict(bc[oi]); tags = d.pop("_tags"); inj, region, hold = pts[pt]
        rows.append({"idx": lid, "block": "nested", "beam": "impact", "injector_point": pt, "injector": inj, "knobs": {**fixed, **d},
                     "linac_id": lid, "linac_region": tags["phase_region"], "injector_region": region, "holdout": hold, **tags})
    for j in sorted(rng.choice(a.n, size=int(round(a.pair_frac * a.n)), replace=False).tolist()):
        r = rows[j]
        rows.append({**r, "idx": len(rows), "block": "paired_golden", "injector_point": "golden",
                     "injector": {k: float(v) for k, v in golden.items()}, "injector_region": "golden", "pair_of": r["injector_point"]})
    cfg = yaml.safe_load((STAGE2[0] / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": a.workers, "sweep_set": FRAME, "linac_sweep_set": LINAC,
                "injector_sweep_set": "inj13f"})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        "# stageG_stage3_make.py (xtcav-gpsr-tuning): retrain batch in the 39-input frame xtcav29_l0b25_inj13f (twobunch-s2e-rl\n"
        "# stageG-retrain3); set-up as stage 2 (cavity feedback on the design reference, single pass, 320 CSR bins); hand-written\n"
        "# manifest on cached Impact-T beams; run with scripts/stageG_campaign_run_retrain3.sh\n" + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "stage3.json").write_text(json.dumps({
        "frame": FRAME, "box": BOX, "measured_scan_region": WORK, "measured_sextupoles": MEAS, "fitted_x_mm": FITTED_X, "fixed": fixed,
        "seed": a.seed, "n_nested": a.n, "n_paired": len(rows) - a.n}, indent=1))
    (out / "l0af_reference.json").write_text((STAGE2[0] / "l0af_reference.json").read_text())
    (out / "beams").mkdir()
    seen = set()
    for camp in [S1.SRC] + STAGE2:
        for d in sorted((camp / "beams").iterdir()):
            if d.is_dir() and d.name not in seen:
                (out / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True); seen.add(d.name)
    print(f"{out}: {a.n} rows + {len(rows) - a.n} paired = {len(rows)} ({sum(r['holdout'] for r in rows)} held out), "
          f"{len(set(pick))} injector points of {len(pts)}, {len(seen)} beam folders linked, {a.workers} workers")
    for k in ("L1PhaseSet", "L2PhaseSet", "S1ELkG", "S1EL_xOffset", "S2EL_xOffset", "S1EL_yOffset", "Q1ELkG", "Q3ERkG", "BC20EnergyOffset"):
        v = np.array([r["knobs"][k] for r in rows]); print(f"  {k:18s} [{v.min():11.5g}, {v.max():11.5g}] median {np.median(v):11.5g}")


if __name__ == "__main__":
    main()
