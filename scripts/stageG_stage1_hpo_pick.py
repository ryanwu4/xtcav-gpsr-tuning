"""Recipe tests on the stage-1 rows (Ryan 11-12: queue further tests, let the results choose the settings): rank
the scored runs and print the trainer options of the best one.

  python scripts/stageG_stage1_hpo_pick.py [--tags a b ...] [--shell]
Registry results/stageG/stage1/hpo_registry.json: {tag: {"extra": trainer options beyond the baseline, "lr": ...}}
(the queue script adds a run when it launches it). Score of a run = geometric mean, over the held-out injector
points, of its error divided by the baseline model's ("full": lr 1e-4, 18,500 steps) for: spacing, the x / x-angle /
y offsets between the bunches, and per bunch the length, x size, y size and x core emittance (all compared at
XTCAVF), and, counted four times (a quarter of the weight: it is what the image fits depend on), the image
error against Bmad on the E331 steps. Below 1 = better than the baseline. Beside it the ranking quality (Ryan 11-12: gradient directions for
tuning): the mean rank correlation of prediction and truth over the same quantities. The best run is the lowest
score among those whose mean rank correlation is not more than 0.02 below the best one's. --shell prints BEST_TAG /
BEST_EXTRA / BEST_LR lines for the queue script.
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "stageG" / "stage1"
ABS = ["bunch_spacing", "x_offset", "xp_offset", "y_offset"]
REL = [f"{b}_{q}" for b in ("drive", "witness") for q in ("sigma_z", "sigma_x", "sigma_y", "core_emit_x")]


def errors(tag):
    s = json.loads((OUT / "surrogate" / f"{tag}.json").read_text())["sets"]["holdout"]
    return {**{k: s[k]["rms"] for k in ABS}, **{k: np.log1p(s[k]["rel_rms"]) for k in REL}}


def image(tag):
    return json.loads((OUT / "surrogate" / f"{tag}_images.json").read_text())["summary"]["tv_sur_bmad"]


def ranks(tag):
    s = json.loads((OUT / "surrogate" / f"{tag}.json").read_text())["sets"]["holdout"]
    return float(np.mean([s[k]["spearman"] for k in ABS + REL]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--shell", action="store_true")
    ap.add_argument("--score-of", default=None, metavar="TAG", help="print that run's score only")
    ap.add_argument("--beats", nargs=2, default=None, metavar=("TAG", "REF"), help="print 1 if TAG scores at least 3 %% below REF, else 0")
    ap.add_argument("--register", nargs=5, default=None, metavar=("TAG", "EXTRA", "LR", "EPOCHS", "NOTE"), help="add a run to the registry and exit")
    a = ap.parse_args()
    reg = json.loads((OUT / "hpo_registry.json").read_text())
    if a.register:
        tag, extra, lr, epochs, note = a.register
        reg[tag] = {"extra": extra, "lr": lr, "epochs": int(epochs), "note": note}
        (OUT / "hpo_registry.json").write_text(json.dumps(reg, indent=1))
        return
    base = errors("full")
    rows = []
    for tag in (a.tags or list(reg)):
        if not (OUT / "surrogate" / f"{tag}.json").exists() or not (OUT / "surrogate" / f"{tag}_images.json").exists(): continue
        e = errors(tag); r = {k: e[k] / base[k] for k in base}
        r["image"] = image(tag) / image("full")
        rows.append((float(np.exp(np.mean(np.log(list(r.values()) + 3 * [r["image"]])))), tag, r, ranks(tag)))
    rows.sort()
    top = max(r[3] for r in rows)
    ok = [r for r in rows if r[3] >= top - 0.02]
    by = {tag: sc for sc, tag, _, _ in rows}
    if a.score_of:
        print(f"{by[a.score_of]:.4f}")
        return
    if a.beats:
        print(int(by[a.beats[0]] < 0.97 * by[a.beats[1]]))
        return
    if a.shell:
        best = ok[0][1]
        tw = {t: sc for sc, t, _, _ in rows}.get("full_tw", 9.0)
        print(f"BEST_TAG={best}\nBEST_EXTRA='{reg[best]['extra']}'\nBEST_LR={reg[best]['lr']}\nBEST_EPOCHS={reg[best].get('epochs', 500)}\n"
              f"BEST_SCORE={ok[0][0]:.3f}\nTW_HELPS={int(tw < 0.97)}")
        return
    for sc, tag, r, rk in rows:
        print(f"{tag:14s} score {sc:.3f} | image error {image(tag):.2f} | mean rank correlation {rk:.2f} | spacing {r['bunch_spacing']:.2f} | x offset {r['x_offset']:.2f} | x angle {r['xp_offset']:.2f} | y offset {r['y_offset']:.2f} | "
              f"lengths {r['drive_sigma_z']:.2f} / {r['witness_sigma_z']:.2f} | x sizes {r['drive_sigma_x']:.2f} / {r['witness_sigma_x']:.2f} | "
              f"x core emittance {r['drive_core_emit_x']:.2f} / {r['witness_core_emit_x']:.2f} | options: {reg[tag]['extra'] or '(baseline)'}")


if __name__ == "__main__":
    main()
