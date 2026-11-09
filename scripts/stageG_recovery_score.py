"""Stage G identifiability study (Ryan 11-08): how close a recovery fit (run_stageE_fit --e331-targets <truth dir>)
gets to the known answer (stageG_truth_targets.py's truth.json).

Input-pull error (fitted - true, prior sigma) per input, its rms over all inputs and per group, and, with a subspace
file, the rms of the error inside and outside the identified directions; per-run L2 shift / scan gain / L1 shift
errors; streak error; the fit's own image error (surrogate vs the Bmad-made targets).

  python scripts/stageG_recovery_score.py results/stageE/fits/E331_R_gb_full.json results/stageG/truth/gb \\
      [--subspace results/stageG/identifiability/subspace_E331_scratch_prior_cut0.05.json]
-> <fit>.recovery.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
INJECTOR = ("laser_timing_ps", "GUNF:rf_field_scale", "GUNF:theta0_deg", "distgen:t_dist:dists:d2:avg_t:value",
            "drive_fraction", "distgen:total_charge:value", "L0AF_phase_offset_deg", "SOL10111:solenoid_field_scale",
            "distgen:r_dist:sigma_xy:value", "distgen:r_dist:truncation_radius:value", "distgen:start:MTE:value",
            "distgen:t_dist:dists:d1:sigma_t:value", "distgen:t_dist:dists:d2:sigma_t:value")
SEXT = ("S1ELkG", "S2ELkG", "S3ELkG", "S1ER_dkG", "S2ER_dkG", "S3ER_dkG")


def group(k):
    if k in INJECTOR:
        return "injector"
    if k in SEXT:
        return "sextupoles"
    if k.startswith("ff:"):
        return "final focus"
    if "Offset" in k and ("S1E" in k or "S2E" in k or "S3E" in k):
        return "movers"
    return "linac and other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("truth_dir")
    ap.add_argument("--subspace", default=None)
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    f = min(d["fits"], key=lambda q: q["final_img_loss"])
    tr = json.loads((REPO / a.truth_dir / "truth.json").read_text())
    pulls = dict(f["pulls"]["E331"])
    pulls.update({f"ff:{k}": v["pull"] for k, v in f.get("ff", {}).get("E331", {}).items()})
    names = list(tr["pulls"])
    fitted = np.array([pulls.get(k, 0.0) for k in names])           # frozen inputs sit at the prior (pull 0)
    true = np.array([tr["pulls"][k] for k in names])
    err = fitted - true
    out = {"fit": a.fit, "truth": a.truth_dir, "image_error_fit": f["final_img_loss"],
           "pull_error_rms": float(np.sqrt(np.mean(err ** 2))), "pull_truth_rms": float(np.sqrt(np.mean(true ** 2))),
           "per_input": {k: {"true": float(t), "fitted": float(v), "error": float(e), "free": k in pulls}
                         for k, t, v, e in zip(names, true, fitted, err)}}
    out["per_group"] = {g: float(np.sqrt(np.mean([e ** 2 for k, e in zip(names, err) if group(k) == g])))
                        for g in dict.fromkeys(map(group, names))}
    if a.subspace:
        sd = json.loads((REPO / a.subspace).read_text())
        assert sd["names"] == names, "subspace inputs differ"
        V = np.array(sd["directions"])
        e_in, t_in = V.T @ err, V.T @ true
        out["subspace"] = {"file": a.subspace, "k": V.shape[1],
                           "error_rms_inside": float(np.sqrt(np.sum(e_in ** 2) / V.shape[1])),
                           "truth_rms_inside": float(np.sqrt(np.sum(t_in ** 2) / V.shape[1])),
                           "error_rms_outside": float(np.sqrt(np.sum((err - V @ e_in) ** 2) / max(1, len(names) - V.shape[1])))}
    runs = {}
    for key, r in f["per_run"].items():
        t = tr["per_run"].get(key)
        if t is None:
            continue
        runs[key] = {c: float(r[c] - t[c]) for c in ("l2_ref_deg", "l2_gain", "l1_deg")}
    out["per_run_error"] = runs
    out["per_run_error_rms"] = {c: float(np.sqrt(np.mean([v[c] ** 2 for v in runs.values()]))) for c in ("l2_ref_deg", "l2_gain", "l1_deg")}
    vf = [r["veff_frac"] for r in f["per_run"].values()]
    out["streak_error"] = float(np.mean(vf) - tr["veff_frac"])
    dst = REPO / (a.fit[:-5] + ".recovery.json")
    dst.write_text(json.dumps(out, indent=1))
    s = out.get("subspace", {})
    print(f"{Path(a.fit).stem}: image {out['image_error_fit']:.4f}; pull error rms {out['pull_error_rms']:.2f} "
          f"(truth rms {out['pull_truth_rms']:.2f})"
          + (f"; identified directions {s['error_rms_inside']:.2f} (truth {s['truth_rms_inside']:.2f}), outside {s['error_rms_outside']:.2f}" if s else "")
          + "; groups " + ", ".join(f"{g} {v:.2f}" for g, v in out["per_group"].items())
          + f"; streak {out['streak_error']:+.3f}; per-run L2 {out['per_run_error_rms']['l2_ref_deg']:.2f} deg, gain {out['per_run_error_rms']['l2_gain']:.3f}")


if __name__ == "__main__":
    main()
