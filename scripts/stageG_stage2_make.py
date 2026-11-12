"""Broader generation in the energy-feedback frame, one batch (Ryan 11-11 / 11-12): new injector points, each with a
few Bmad rows drawn as in stage 1, plus paired rows; set-up as stage 1 (Bmad 20261023, cavity feedback on the design
reference, single pass, 320 CSR bins). Each batch is its own campaign folder, complete and usable on its own.

  python scripts/stageG_stage2_make.py --name energyfb_stage2a_2026-11-12 --points 500 --seed 20261201
-> twobunch-s2e-rl/data/<name>/{config.yaml, manifest.json, stage2.json, l0af_reference.json, beams/ (links to the
   cached Stage F beams, incl. the golden one; new beams are generated into it)};
   run with scripts/stageG_campaign_run_cleanenv.sh <absolute dir>

Design (decisions in docs/stageG_log.md 11-11):
  injector points   --points new ones (Impact-T, 50k particles): half by Latin hypercube over the whole injector box
                    (inj13f), half with the five beam-shape inputs redrawn inside Stage F's operating region
                    (stage-1 config design.injector.region.box); 10 % of the points held out (rows flagged holdout)
  rows per point    --rows-per-point on average (6.4, stage 1's ratio: 6 or 7 each), every row a fresh linac / BC20
                    draw in the stage-1 sub-blocks (stageG_stage1_make.draw): L1 / L2 50 % near the measured scans,
                    50 % whole box; sextupoles 80 % near the readbacks; movers 70 % +-1 mm, 30 % +-2 mm.
                    The scan region's L2 range is -47 .. -34 deg (stage 1: -45 .. -32; Ryan 11-11)
  paired rows       --pair-frac (0.22) of those rows re-run with the golden injector beam at the same linac / BC20
                    settings and the same Bmad seed (blocks "nested" / "paired_golden", as Stage F), so the trainer's
                    paired-row loss can be used; a paired row is held out if its partner's injector point is
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageG_stage1_make as S1  # noqa: E402
from twobunch_s2e_rl.datagen.injector_campaign import _lhs, _region_injector_draws  # noqa: E402
from twobunch_s2e_rl.datagen.sweep_params import injector_golden, resolve_sweep_set  # noqa: E402

STAGE1 = S1.TB / "data" / "energyfb_stage1_2026-11-10"
WORK_L2 = (-47.0, -34.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--points", type=int, required=True)
    ap.add_argument("--rows-per-point", type=float, default=6.4)
    ap.add_argument("--pair-frac", type=float, default=0.22)
    ap.add_argument("--holdout-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=120)
    a = ap.parse_args()
    out = S1.TB / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists")
    rng = np.random.default_rng(a.seed)
    cfg = yaml.safe_load((STAGE1 / "config.yaml").read_text())
    ikeys, ilo, ihi, _ = resolve_sweep_set("inj13f")
    golden = injector_golden(ikeys)
    n_full = a.points // 2
    pts = [(f"{a.name.split('_')[1]}full{j}", dict(zip(ikeys, map(float, r))), "full") for j, r in enumerate(_lhs(n_full, ilo, ihi, a.seed + 20))]
    pts += [(f"{a.name.split('_')[1]}reg{j}", p, "region") for j, p in
            enumerate(_region_injector_draws(a.points - n_full, cfg["design"]["injector"]["region"]["box"], ikeys, ilo, ihi, a.seed + 21))]
    hold = set(rng.choice(len(pts), size=int(round(a.holdout_frac * len(pts))), replace=False).tolist())
    n = int(round(a.points * a.rows_per_point))
    per = np.full(len(pts), n // len(pts)); per[rng.choice(len(pts), size=n - per.sum(), replace=False)] += 1
    owner = rng.permutation(np.repeat(np.arange(len(pts)), per))
    # linac / BC20 draws in stage 1's sub-blocks, with the scan region's L2 range moved
    S1.WORK["L2PhaseSet"] = WORK_L2
    groups, bc = [], []
    for work, nw in ((True, n // 2), (False, n - n // 2)):
        for meas, nm in ((True, int(round(0.8 * nw))), (False, nw - int(round(0.8 * nw)))):
            nc = int(round(0.7 * nm))
            groups += [(work, meas, True, nc), (work, meas, False, nm - nc)]
    for i, (work, meas, core, m) in enumerate(groups):
        bc += [dict(d, _tags={"phase_region": "measured_scans" if work else "box", "sextupole_region": "measured" if meas else "box",
                              "mover_range": "1mm" if core else "2mm"}) for d in S1.draw(m, work, meas, core, a.seed + 1 + i)]
    order = rng.permutation(n)
    fixed = json.loads((STAGE1 / "stage1.json").read_text())["fixed"]
    rows = []
    for lid, (pi, oi) in enumerate(zip(owner, order)):
        d = dict(bc[oi]); tags = d.pop("_tags"); tag, inj, region = pts[pi]
        rows.append({"idx": lid, "block": "nested", "beam": "impact", "injector_point": tag, "injector": inj, "knobs": {**fixed, **d}, "linac_id": lid,
                     "linac_region": tags["phase_region"], "injector_region": region, "holdout": int(pi) in hold, **tags})
    for j in sorted(rng.choice(n, size=int(round(a.pair_frac * n)), replace=False).tolist()):
        r = rows[j]
        rows.append({**r, "idx": len(rows), "block": "paired_golden", "injector_point": "golden", "injector": {k: float(v) for k, v in golden.items()},
                     "injector_region": "golden", "pair_of": r["injector_point"]})
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": a.workers})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        "# stageG_stage2_make.py (xtcav-gpsr-tuning): broader generation in the energy-feedback frame, one batch; set-up as stage 1\n"
        "# (cavity feedback on the design reference, single pass, ISR fluctuations off, 320 CSR bins); hand-written manifest with new\n"
        "# injector points and golden-injector paired rows; run on the clean env (scripts/stageG_campaign_run_cleanenv.sh)\n" + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "stage2.json").write_text(json.dumps({
        "box": S1.BOX, "measured_scan_region": {k: list(v) for k, v in S1.WORK.items()}, "measured_sextupoles": S1.MEAS, "fixed": fixed, "seed": a.seed,
        "points": [{"injector_point": t, "injector_region": reg, "holdout": i in hold, "rows": int(per[i])} for i, (t, _, reg) in enumerate(pts)],
        "n_nested": n, "n_paired": len(rows) - n}, indent=1))
    (out / "l0af_reference.json").write_text((STAGE1 / "l0af_reference.json").read_text())
    (out / "beams").mkdir()
    for d in sorted((S1.SRC / "beams").iterdir()):
        if d.is_dir():
            (out / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True)
    print(f"{out}: {len(pts)} new injector points ({len(hold)} held out), {n} rows + {len(rows) - n} paired = {len(rows)} "
          f"({sum(r['holdout'] for r in rows)} held out), {a.workers} workers")
    for k in ("L1PhaseSet", "L2PhaseSet", "S1ELkG", "S2EL_xOffset", "BC14EnergyOffset", "L0BPhaseSet"):
        v = np.array([r["knobs"][k] for r in rows]); print(f"  {k:18s} [{v.min():11.5g}, {v.max():11.5g}] median {np.median(v):11.5g}")


if __name__ == "__main__":
    main()
