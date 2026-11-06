"""Stage G: the BC20 re-sampling block (Ryan 11-05). The fit priors and the surrogate's training data put the BC20
sextupoles at golden +-10 %, but the machine ran S1EL 1400 / S2EL -3200 / S3EL -1150 on 04-15 and S1EL 1200 / S2EL
-3200 (S2ER -3397) / S3EL -1150 on 11-05 (facet2-twobunch-rl-deploy optics_test); the LI19 launch quads were frozen
at the 04-15 readbacks (11-05: 871 +9.5 %). Rows are crossed with Stage F's cached Impact-T beams (Bmad only).

Each row copies one Stage F "nested" row from the E300 / E331 operating region (linac_region controller, not held
out): its injector point and linac knobs (L0B, L1, L2, energies, Q6E; the FF quads and correctors too, which do
not reach MFFF). It then redraws the BC20 knobs, by LHS:
  sextupole strengths  80 % measured region S1EL 1000..1700, S2EL -3600..-2800, S3EL -1300..-1000;
                       20 % golden +-10 % (the old xtcav23 box)
  left/right asymmetry S1ER, S2ER, S3ER = the left value + U(-300, 300) kG (symmetricSextupoleStrengths False)
  launch quads         Q19851kG, Q19871kG = the 04-15 readbacks +-12 %
  sextupole movers     80 % golden +-0.75 mm, 20 % golden +-1.5 mm
Beams are saved at MFFF (the new surrogate output plane) and XTCAVF. Config = Stage F's with name / output_dir /
design seed / save_beams_at / fixed_overrides changed.

  python scripts/stageG_make_bc20_block.py --n 3000
  then: scripts/stageG_bc20_run.sh
-> twobunch-s2e-rl/data/bc20_2026-11-05/{config.yaml, manifest.json, beams/ (symlinks to Stage F's), l0af_reference.json}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
WT = TB / ".worktrees" / "stageF_campaign"
SRC = TB / "data" / "stageF_2026-11-04"
CFG = WT / "configs" / "datagen" / "stageF_2026-11-04.yaml"
OUT = TB / "data" / "bc20_2026-11-05"
sys.path.insert(0, str(WT / "src"))
from twobunch_s2e_rl.datagen.sweep_params import EXPANDED_PARAMS  # noqa: E402

GOLDEN = {"S1ELkG": 2089.4846449653, "S2ELkG": -3954.374460403, "S3ELkG": -1087.9568814486}
MEASURED = {"S1ELkG": (1000.0, 1700.0), "S2ELkG": (-3600.0, -2800.0), "S3ELkG": (-1300.0, -1000.0)}
LAUNCH = {"Q19851kG": -63.76368742523523, "Q19871kG": 42.49972197426665}   # 04-15 readbacks (Stage F fixed_overrides)
ASYM_KG, LAUNCH_FRAC = 300.0, 0.12
MOVERS = [k for k in EXPANDED_PARAMS if k.endswith(("_xOffset", "_yOffset"))]
MOVER_CORE_M, MOVER_TAIL_M, TAIL_FRAC, GOLDEN_FRAC = 0.75e-3, 1.5e-3, 0.20, 0.20


def draw(n, golden_region, tail, seed):
    """n rows of BC20 knobs (dicts)."""
    dims = 3 + 3 + 2 + len(MOVERS)
    u = qmc.LatinHypercube(d=dims, seed=seed).random(n)
    rows = []
    for v in u:
        r, j = {}, 0
        for k in ("S1ELkG", "S2ELkG", "S3ELkG"):
            lo, hi = ((0.9 * GOLDEN[k], 1.1 * GOLDEN[k]) if golden_region else MEASURED[k])
            lo, hi = min(lo, hi), max(lo, hi)
            r[k] = lo + v[j] * (hi - lo); j += 1
        for k in ("S1", "S2", "S3"):
            r[f"{k}ERkG"] = r[f"{k}ELkG"] + (2 * v[j] - 1) * ASYM_KG; j += 1
        for k, c in LAUNCH.items():
            r[k] = c * (1 + (2 * v[j] - 1) * LAUNCH_FRAC); j += 1
        half = MOVER_TAIL_M if tail else MOVER_CORE_M
        for k in MOVERS:
            r[k] = EXPANDED_PARAMS[k][2] + (2 * v[j] - 1) * half; j += 1
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--workers", type=int, default=110)
    a = ap.parse_args()
    if (OUT / "manifest.json").exists():
        sys.exit(f"{OUT}/manifest.json exists")
    src = json.loads((SRC / "manifest.json").read_text())
    base = [r for r in src if r["block"] == "nested" and r["linac_region"] == "controller" and not r["holdout"]]
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(base), size=a.n, replace=True)
    n_gold = int(round(GOLDEN_FRAC * a.n))
    groups = []                                    # (golden_region, tail) sub-blocks, each its own LHS
    for g, ng in ((True, n_gold), (False, a.n - n_gold)):
        nt = int(round(TAIL_FRAC * ng))
        groups += [(g, True, nt), (g, False, ng - nt)]
    bc20 = []
    for i, (g, t, m) in enumerate(groups):
        bc20 += [dict(d, _golden=g, _tail=t) for d in draw(m, g, t, a.seed + 1 + i)]
    order = rng.permutation(a.n)
    rows = []
    for idx, (bi, oi) in enumerate(zip(pick, order)):
        b, d = base[bi], dict(bc20[oi])
        tags = {"sextupole_region": "golden" if d.pop("_golden") else "measured", "mover_range": "tail" if d.pop("_tail") else "core"}
        knobs = {**b["knobs"], **d}
        rows.append({"idx": idx, "block": "nested", "beam": "impact", "injector_point": b["injector_point"],
                     "injector": b["injector"], "knobs": knobs, "linac_id": idx, "linac_region": "bc20",
                     "injector_region": b["injector_region"], "holdout": False, "stageF_base_idx": b["idx"], **tags})
    cfg = yaml.safe_load(CFG.read_text())
    cfg.update(name=OUT.name, output_dir=str(OUT), n_workers=int(a.workers), save_beams_at=["MFFF", "XTCAVF"])
    cfg["design"]["seed"] = int(a.seed)
    cfg["fixed_overrides"] = {**cfg["fixed_overrides"], "symmetricSextupoleStrengths": False}
    OUT.mkdir(parents=True)
    (OUT / "config.yaml").write_text(f"# stageG_make_bc20_block.py: {CFG} with name / output_dir / n_workers / design.seed / "
                                     "save_beams_at / fixed_overrides (symmetricSextupoleStrengths False) changed; manifest "
                                     "hand-written\n" + yaml.safe_dump(cfg, sort_keys=False))
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1))
    (OUT / "l0af_reference.json").write_text((SRC / "l0af_reference.json").read_text())
    (OUT / "beams").mkdir()
    n_link = 0
    for d in sorted((SRC / "beams").iterdir()):
        if d.is_dir():
            (OUT / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True); n_link += 1
    K = {k: np.array([r["knobs"][k] for r in rows]) for k in ("S1ELkG", "S2ELkG", "S3ELkG", "S1ERkG", "S2ERkG", "S3ERkG",
                                                              "Q19851kG", "Q19871kG", "S2EL_xOffset")}
    print(f"{OUT}: {len(rows)} rows from {len(set(pick))} of {len(base)} Stage F base rows, "
          f"{len(set(r['injector_point'] for r in rows))} injector points; {n_link} beam dirs linked")
    for k, v in K.items():
        print(f"  {k:14s} [{v.min():10.4g}, {v.max():10.4g}]  median {np.median(v):10.4g}")


if __name__ == "__main__":
    main()
