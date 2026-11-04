"""Stage E: Tier-0-style real features of the E331 runs (per-shot energy-gated drive-witness
separation) for the S2E window selection.

The deployed Tier-0 extractor (twobunch-s2e-rl/scripts/xtcav_real_features.py) assumes interleaved
TCAV signs, TCAV-off shots inside the run and the E300 camera ROI. Here, per classified on-shot of
an E331 run: the processed frame of the Stage E targets (aligned full-width hand crop, the 16035
row-distortion reference, the same preprocessing), then twobunch_s2e_rl.xtcav_metrics.
energy_gated_image_features, the shared function the S2E side uses, with the logbook streak
calibration (14.19 um/um). Only the run's own TCAV sign exists.

  PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_real_features.py [--rowref2] E331_16021 ...
-> XTCAV_analysis/sim2real/results/tier0_real_features/E331_<run>/{features.npz, summary.json}
   --rowref2 (Ryan 11-03): the fit targets' row convention instead of the pooled 16035 reference: step-matched
   16035 references for the runs at its setpoint (run_stageE_fit.E331_ROWREF_MATCHED), none for the others;
   -> features_rowref2.npz, summary_rowref2.json
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src")
from build_targets_variants import clean_refs, matched_refs  # noqa: E402
from twobunch_s2e_rl.xtcav_metrics import energy_gated_image_features  # noqa: E402
from xtcav_gpsr_tuning import targets_real as T  # noqa: E402

OUT = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier0_real_features")
CAL_SCALED = 14.19          # um on screen per um of bunch, E331 logbook 2026-05-01 07:52
ROW_REF = "E331_16035"


MATCHED = ("E331_16021", "E331_16022")      # run_stageE_fit.E331_ROWREF_MATCHED (streaked runs)


def main():
    v2 = "--rowref2" in sys.argv[1:]
    names = [n for n in sys.argv[1:] if not n.startswith("--")]
    _, cls_r, sps_r, a_r, _ = T.load_dataset(ROW_REF)
    refs_r = clean_refs(a_r, cls_r, sps_r)
    for name in names:
        refs = ((matched_refs(refs_r, ROW_REF, name) if name in MATCHED else {}) if v2
                else {None: refs_r[None]})
        ds, cls, steps, a, _ = T.load_dataset(name)
        scan_vals = np.asarray(ds.params["scanVals"], float)
        on = sorted([(int(i), 1.0) for i in cls["ix_plus"]] + [(int(i), -1.0) for i in cls["ix_neg"]])
        keys = ("step", "scan_val", "streak_sign", "charge_nC", "eg_ok", "eg_Q_low_nC", "eg_Q_high_nC",
                "eg_sep_mean_um", "eg_sep_median_um", "eg_split_row", "counts")
        F = {k: np.full(len(on), np.nan) for k in keys}
        for k, (i, sgn) in enumerate(on):
            st = int(steps[i])
            F["step"][k], F["streak_sign"][k] = st, sgn
            F["scan_val"][k] = scan_vals[st - 1] if 1 <= st <= len(scan_vals) else np.nan
            f = T.processed_frame(a, i, refs, st)          # refs {} = no row correction
            F["counts"][k] = f.sum()
            if f.sum() <= 0:
                continue
            x_mm = np.arange(f.shape[1]) * T.PIXEL_UM * 1e-3
            y_mm = np.arange(f.shape[0]) * T.PIXEL_UM * 1e-3
            eg = energy_gated_image_features(f, x_mm, y_mm, CAL_SCALED, 1.0)
            F["eg_ok"][k] = float(eg["ok"])
            if eg["ok"]:
                F["eg_Q_low_nC"][k], F["eg_Q_high_nC"][k] = eg["band_low_y"]["Q_nC"], eg["band_high_y"]["Q_nC"]
                F["eg_sep_mean_um"][k], F["eg_sep_median_um"][k] = eg["separation_mean_um"], eg["separation_median_um"]
                F["eg_split_row"][k] = eg["split_row"]
        # dead frames out, as the targets (0.2 x the run median counts)
        dead = F["counts"] < 0.2 * np.nanmedian(F["counts"][F["counts"] > 0])
        for k in ("eg_ok", "eg_sep_mean_um", "eg_sep_median_um"):
            F[k][dead] = np.nan
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        sfx = "_rowref2" if v2 else ""
        np.savez_compressed(out / f"features{sfx}.npz", **F)
        (out / f"summary{sfx}.json").write_text(json.dumps({
            "dataset": name, "scan": {"vals": scan_vals.tolist()}, "cal_scaled": CAL_SCALED,
            "cal_source": "E331 logbook 05-01 07:52 (1035 um/deg)",
            "row_ref": (f"{ROW_REF} step-matched" if name in MATCHED else "none") if v2 else ROW_REF,
            "hand_crop": list(a._hand_crop), "n_on": len(on), "n_dead": int(dead.sum())}, indent=1))
        med = [np.nanmedian(F["eg_sep_median_um"][F["step"] == s]) for s in range(1, len(scan_vals) + 1)]
        print(f"{name}: {len(on)} on-shots, {int(dead.sum())} dead; per-step median separation "
              f"{np.nanmin(med):.0f}..{np.nanmax(med):.0f} um (min at scan {scan_vals[int(np.nanargmin(med))]:+.2f})",
              flush=True)


if __name__ == "__main__":
    main()
