"""Table of joint E300 + E331 fits against the single-session fits (scripts/stageG_joint_fits.sh): what binding the
two days' machine states costs each session.

Per fit and session: the image term of the loss (comparable only between fits of the same sessions: the noise weights'
median is taken over the fitted sessions' targets), the image distance on the fitted and the held-out steps (mean over
the runs' steps of score_full, comparable between any fits), the session's L1 / L2 offsets, streak, median scan gain and
rms input pull. With --inputs: every machine input's pull per fit and session (prior sigma of that fit and session).

  python scripts/stageG_joint_compare.py E300_H_long_e331conv E331_H_long_limits_psdl1_gain088 \\
      E300+E331_H_long_separate E300+E331_H_long_bound E300+E331_H_long_bound_sext [--inputs]
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FITS = REPO / "results" / "stageE" / "fits"


def load(tag):
    d = json.loads((FITS / f"{tag}.json").read_text())
    return d, min(d["fits"], key=lambda q: q["final_img_loss"])


def split_tv(d, ses, split):
    s = [v[split] for k, v in d["score_full"]["summary"].items() if k.startswith(ses + "/") and v.get(split, {}).get("n")]
    return sum(q["tv"] * q["n"] for q in s) / sum(q["n"] for q in s) if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--inputs", action="store_true")
    a = ap.parse_args()
    fits = {t: load(t) for t in a.tags}
    print(f"{'fit':34s} {'ses':5s} {'img term':>8s} {'fitted':>7s} {'held':>7s} {'L1 ses':>7s} {'L2 ses':>7s} {'streak':>7s} {'gain':>6s} {'rms pull':>8s}  per-run fitted")
    for t, (d, b) in fits.items():
        for ses in d["sessions"]:
            runs = {k: v for k, v in b["per_run"].items() if k.startswith(ses + "/")}
            r0 = next(iter(runs.values()))
            p = np.array(list(b["pulls"][ses].values()))
            per = " ".join(f"{k.split('/')[1]} {v['fit']['tv']:.3f}" for k, v in d["score_full"]["summary"].items() if k.startswith(ses + "/"))
            print(f"{t:34s} {ses:5s} {b['per_session_img'][ses]:8.4f} {split_tv(d, ses, 'fit'):7.4f} {split_tv(d, ses, 'heldout'):7.4f} "
                  f"{r0.get('l1_session_deg', float('nan')):+7.2f} {r0.get('l2_session_deg', float('nan')):+7.2f} {100 * r0['veff_frac']:+6.1f}% "
                  f"{np.median([v['l2_gain'] for v in runs.values()]):6.2f} {np.sqrt(np.mean(p ** 2)):8.2f}  {per}")
    if a.inputs:
        cols = [(t, ses) for t, (d, _) in fits.items() for ses in d["sessions"]]
        names = list(fits[a.tags[0]][1]["pulls"][fits[a.tags[0]][0]["sessions"][0]])
        print("\ninput pulls (sigma); columns: " + ", ".join(f"{i} = {t} {ses}" for i, (t, ses) in enumerate(cols)))
        for n in names:
            print(f"{n[-44:]:44s} " + " ".join(f"{fits[t][1]['pulls'][ses].get(n, float('nan')):+6.2f}" for t, ses in cols))
        ff = sorted({k for t, ses in cols for k in fits[t][1].get("ff", {}).get(ses, {})})
        for n in ff:
            print(f"{'ff:' + n:44s} " + " ".join(f"{fits[t][1].get('ff', {}).get(ses, {}).get(n, {}).get('pull', float('nan')):+6.2f}" for t, ses in cols))


if __name__ == "__main__":
    main()
