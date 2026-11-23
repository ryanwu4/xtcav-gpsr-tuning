"""Start states of a joint fit with one bound machine state (run_stageE_fit.py --variant A), one file per session.

From each session's own single-session fit:
  bound inputs          at their prior centres (the shared delta_raw is 0), as a single-session full fit starts
  session's own inputs  as its own fit has them (delta_sess_raw; only the session knobs are read from it)
  everything else       (per-run L1 / L2 shifts and scan gains, session offsets, streak, energy scale, blur, FF settings,
                        spectrometer tweaks) as its own fit has it
Passing a single-session fit JSON to --init-state directly would not do this: the second file's inputs would overwrite
the shared ones for both sessions and the session knobs would start at their centres.

  python scripts/stageG_joint_start.py results/stageE/fits/E300_H_long_e331conv.json \\
      results/stageE/fits/E331_H_long_limits_psdl1_gain088.json --tag bound
-> results/stageE/fits/<fit tag>_start_<tag>.json for each file (bare states for --init-state, in the order given)
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="+")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    for f in a.fits:
        d = json.loads((REPO / f).read_text())
        assert len(d["sessions"]) == 1, f"{f}: a single-session fit is needed"
        st = dict(min(d["fits"], key=lambda q: q["final_img_loss"])["state"][0])
        assert "delta_sess_raw" not in st, f"{f}: already a bound fit's state"
        st["delta_sess_raw"] = list(st["delta_raw"])
        st["delta_raw"] = [0.0] * len(st["delta_raw"])
        dst = REPO / "results/stageE/fits" / f"{d['tag']}_start_{a.tag}.json"
        dst.write_text(json.dumps({"source_fit": f, "note": "stageG_joint_start.py: bound inputs at their centres", "state": [st]}))
        print(dst.name)


if __name__ == "__main__":
    main()
