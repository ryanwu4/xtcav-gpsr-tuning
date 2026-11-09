"""Stage G identifiability study (Ryan 11-08): score one probe point's Bmad beams through another fit's chain.

stageF_score_bmad_probe.py scores a probe's beams through the fit that made them. Here the beams of PROBE's POINT
rows go through FIT's model at STATE (its targets, per-run settings, streak, render chain), e.g. for a recovery fit:
  - Bmad at the prior state vs the known-answer images (where the fit started, in Bmad):
      stageG_bmad_crossscore.py results/stageE/fits/E331_R_gb_full.json reset s2e_probe_E331_gs gs_reset
  - Bmad at the true machine inputs through the recovered per-run settings and streak:
      stageG_bmad_crossscore.py results/stageE/fits/E331_R_gb_full.json fitted s2e_probe_E331_gb gb
-> results/stageG/identifiability/crossscore_<fit stem>_<state>_<point>.json (rows + summary, as score.json)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageF_score_bmad_probe import build, score_row, summary  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("state", choices=["fitted", "reset"])
    ap.add_argument("probe")
    ap.add_argument("point")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    m, t, pos, fit_rows = build(REPO / a.fit, a.state, a.device)
    recs, missing = [], 0
    for r in (q for q in probe["rows"] if q["point"] == a.point):
        h5, js = pdir / f"sample_{r['idx']:05d}_XTCAVF.h5", pdir / f"sample_{r['idx']:05d}.json"
        key = (r["run"], r["step"])
        ok = js.exists() and json.loads(js.read_text()).get("success", False) and h5.exists() and key in pos
        meas = fit_rows[key]["sep_meas_um"] if key in fit_rows else float("nan")
        if not ok or not meas > 0:
            missing += 1
            continue
        recs.append({**r, **score_row(m, t, pos[key], h5, meas)})
    out = {"fit": a.fit, "state": a.state, "probe": a.probe, "point": a.point, "rows": recs,
           "summary": {"all": {**summary(recs), "missing": missing},
                       "runs": {u: summary([x for x in recs if x["run"] == u]) for u in dict.fromkeys(x["run"] for x in recs)}}}
    dst = REPO / "results/stageG/identifiability" / f"crossscore_{Path(a.fit).stem}_{a.state}_{a.point}.json"
    dst.write_text(json.dumps(out, indent=1))
    s = out["summary"]["all"]
    print(f"{Path(a.fit).stem} {a.state} x {a.probe}/{a.point}: {s['n']} rows ({missing} missing); median image TV "
          f"Bmad {s['tv_bmad_fit']:.3f} (nominal streak {s['tv_bmad_nom']:.3f}), surrogate {s['tv_cnf_fit']:.3f}, "
          f"surrogate vs Bmad {s['tv_cnf_bmad_fit']:.3f}; separation Bmad / target {s['sep_bmad_over_meas_fit']:.3f}")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
