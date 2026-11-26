"""Fitted states of several fits of one day side by side (one column per fit), and how far the fits agree.

  python scripts/stageG_fit_states.py results/stageE/fits/A.json results/stageE/fits/B.json ... [--session E300] [--spread-from 2]

Rows: image loss; pulls (fitted input minus prior centre, in prior widths) rms and largest; the session's L1 / L2
offsets and the streak change as applied; per-run L2 scan gain; the eight sextupole movers in um; then every fitted
input's pull. With three or more fits the last columns give, per input, the mean and the standard deviation over the
fits (columns --spread-from .. end, 1-based; default all) in prior widths: an input whose fitted deviation is larger
than its spread over the starts is a deviation the data ask for, one whose spread is as large as the deviation is not
pinned down. Reads fit result files only (no model is built); a joint fit's file needs --session.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MOVERS = [f"{s}_{a}Offset" for s in ("S1EL", "S2EL", "S2ER", "S1ER") for a in "xy"]


def load(path, session):
    d = json.loads(Path(path).read_text())
    ses = session or d["sessions"][0]
    assert ses in d["sessions"], f"{path}: no session {ses}"
    f = min(d["fits"], key=lambda x: x["final_img_loss"])
    runs = {k.split("/")[1]: v for k, v in f["per_run"].items() if k.startswith(ses + "/")}
    r0 = next(iter(runs.values()))
    sig = d["session_priors"].get("sigma_override", {}).get(ses, {})
    return dict(tag=d["tag"], ses=ses, img=f["per_session_img"][ses], pulls=f["pulls"][ses], runs=runs,
                l1=r0["l1_session_deg"], l2=r0["l2_session_deg"], streak=100 * float(np.mean([v["veff_frac"] for v in runs.values()])),
                mover_um={m: 1e6 * float(sig.get(m, 0.00075)) for m in MOVERS}, minutes=f["fit_seconds"] / 60, model=d["model"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="+")
    ap.add_argument("--session", default=None)
    ap.add_argument("--spread-from", type=int, default=1, help="first column (1-based) that enters the mean and spread")
    a = ap.parse_args()
    F = [load(p, a.session) for p in a.fits]
    names = list(F[0]["pulls"])
    assert all(list(f["pulls"]) == names for f in F), "the fits do not have the same fitted inputs"
    sub = F[a.spread_from - 1:]
    spread = len(sub) >= 3
    w = 9
    line = lambda label, vals, fmt: print(f"{label:44s} " + " ".join(f"{format(v, fmt):>{w}s}" if v is not None else " " * w for v in vals))
    for j, f in enumerate(F):
        print(f"  [{j + 1}] {f['tag']}  ({f['model']}, {f['minutes']:.0f} min)")
    print(f"{F[0]['ses']:44s} " + " ".join(f"{'[' + str(j + 1) + ']':>{w}s}" for j in range(len(F))) + (f" {'mean':>{w}s} {'spread':>{w}s}   (columns {a.spread_from}..{len(F)})" if spread else ""))
    P = np.array([[f["pulls"][k] for k in names] for f in F])
    line("image loss", [f["img"] for f in F], ".4f")
    line("pulls rms", np.sqrt((P ** 2).mean(1)), ".2f")
    line("largest |pull|", np.abs(P).max(1), ".2f")
    print(f"{'  its input':44s} " + " ".join(f"{names[int(np.argmax(np.abs(p)))][-w:]:>{w}s}" for p in P))
    line("inputs with |pull| >= 1.9", [(np.abs(p) >= 1.9).sum() for p in P], "d")
    line("L1 session offset, deg", [f["l1"] for f in F], "+.2f")
    line("L2 session offset, deg", [f["l2"] for f in F], "+.2f")
    line("streak change, %", [f["streak"] for f in F], "+.1f")
    for r in F[0]["runs"]:
        line(f"L2 scan gain, run {r}", [f["runs"][r]["l2_gain"] if r in f["runs"] else None for f in F], ".2f")
    for m in MOVERS:
        line(f"{m}, um", [f["pulls"][m] * f["mover_um"][m] for f in F], "+.0f")
    print("pulls (prior widths)")
    S = np.array([[f["pulls"][k] for k in names] for f in sub])
    for i, k in enumerate(names):
        tail = f" {S[:, i].mean():>+{w}.2f} {S[:, i].std(ddof=1):>{w}.2f}" + ("   *" if abs(S[:, i].mean()) > 2 * S[:, i].std(ddof=1) and abs(S[:, i].mean()) >= 0.5 else "") if spread else ""
        print(f"  {k:42s} " + " ".join(f"{p:>+{w}.2f}" for p in P[:, i]) + tail)
    if spread:
        sd = S.std(ddof=1, axis=0)
        print(f"spread over the {len(sub)} fits, rms over the inputs: {np.sqrt((sd ** 2).mean()):.2f} prior widths; largest {sd.max():.2f} ({names[int(sd.argmax())]}); "
              f"* = mean deviation at least 0.5 widths and more than twice the spread")
    if len(F) >= 2:
        print("distance between fitted states, rms over the inputs (prior widths):")
        for i in range(len(F)):
            print(f"  [{i + 1}] " + " ".join(f"{np.sqrt(((P[i] - P[j]) ** 2).mean()):6.2f}" for j in range(len(F))))


if __name__ == "__main__":
    main()
