"""How much of a fit's image loss each group of fitted machine inputs carries. Nothing is fitted: the fitted state is
evaluated again with groups of inputs put back at their prior centres. Every other parameter of the state (L1 / L2
offsets of the day and per-run shifts, scan gains, streak, energy scale, blur, final-focus settings) stays as fitted, so
the numbers say what the inputs carry at this state, not what a refit without them would reach.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_state_parts.py results/stageE/fits/FIT.json --group robust KEY KEY ... [--group undone KEY ...]
KEY = an input's name in the fit file's pulls. Inputs in no group form the group "rest".
-> prints the image loss with: every input as fitted, every input at its centre, each group alone, each group left
   out, and the groups added one after the other in the order given; results/stageG/parts/<fit tag>.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
OUT = REPO / "results" / "stageG" / "parts"


@torch.no_grad()
def main():
    import run_stageE_fit as F
    import stageF_score_bmad_probe as S

    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--group", nargs="+", action="append", default=[], metavar=("NAME", "KEY"),
                    help="without any group: only the image loss as fitted and with every input at its centre")
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    assert len(d["sessions"]) == 1, "a single-day fit file (use the session's half of a joint fit)"
    m, t, _, _ = S.build(REPO / a.fit, "fitted", "cuda")
    names = list(m.s.fit_knobs)
    groups = {g[0]: list(g[1:]) for g in a.group}
    for g, keys in groups.items():
        for k in keys:
            assert k in names, f"{k} is not a fitted input of this fit"
    named = {k for keys in groups.values() for k in keys}
    assert len(named) == sum(len(v) for v in groups.values()), "an input is in two groups"
    groups["rest"] = [k for k in names if k not in named]
    raw0 = m.delta_raw.detach().clone()

    done = {}

    def loss(keep):
        """image loss with the inputs of the groups in `keep` as fitted and the others at their centres"""
        if frozenset(keep) in done:
            return done[frozenset(keep)]
        on = {k for g in keep for k in groups[g]}
        m.delta_raw.copy_(raw0)
        for i, k in enumerate(names):
            if k not in on:
                m.delta_raw[..., i] = 0.0
        e = F.evaluate([m], [t], {})[0]
        done[frozenset(keep)] = float(e["img"])
        return done[frozenset(keep)]

    G = list(groups)
    res = {"fit": a.fit, "groups": groups, "recorded_final_img_loss": min(q["final_img_loss"] for q in d["fits"]),
           "all": loss(G), "none": loss([]), "alone": {g: loss([g]) for g in G}, "left_out": {g: loss([x for x in G if x != g]) for g in G},
           "added_in_order": {" + ".join(G[:k + 1]): loss(G[:k + 1]) for k in range(len(G))}}
    m.delta_raw.copy_(raw0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{d['tag']}.json").write_text(json.dumps(res, indent=1))
    print(f"== {d['tag']}: {len(names)} fitted inputs; groups " + ", ".join(f"{g} ({len(v)})" for g, v in groups.items()))
    print(f"   every input as fitted      {res['all']:.4f}   (the fit file records {res['recorded_final_img_loss']:.4f})")
    print(f"   every input at its centre  {res['none']:.4f}")
    for g in G:
        print(f"   only {g:10s} as fitted   {res['alone'][g]:.4f}     all but {g:10s} as fitted  {res['left_out'][g]:.4f}")
    print("   added in order: " + "; ".join(f"{k} {v:.4f}" for k, v in res["added_in_order"].items()))
    print(f"-> results/stageG/parts/{d['tag']}.json")


if __name__ == "__main__":
    main()
