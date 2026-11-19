"""Per-shot energy-axis profiles of DTOTR2 from the raw camera frames, with and without the 35-count cut.

The stored images (daq2npz) and their centroids have every pixel below 35 counts set to zero. For the jitter estimate
of the screen's energy calibration (stageG_screen_dispersion_jitter.py --raw) that cut matters: a bunch that gets
shorter gets brighter, more of it passes the cut, and the centroid moves without any energy change. Here each frame is
background-subtracted and repaired exactly as daq2npz does (build_daq_npz.process_frame, fixed-pattern map and hot
pixels), then summed over the time axis inside the daq2npz window (+-256 px about the stored centroid):
  prof      no cut (negative noise kept)
  prof_cut  pixels below 35 counts zeroed (the stored convention)
Shot order = the daq2npz file's.

  python scripts/stageG_screen_energy_profiles.py                 # all runs that have a daq2npz file
-> results/stageG/anchor/energy_profiles/<run>.npz   (prof, prof_cut [shots, rows], y_mm [rows], total, total_cut)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
XT = REPO.parent / "XTCAV_analysis"
sys.path.insert(0, str(XT / "daq2npz"))
from build_daq_npz import ARTIFACT_SAMPLE_MAX, HOT_PIX_THRESHOLD, NOISE_THRESHOLD  # noqa: E402
from daq_io import DAQRun, camera_artifact_map, repair_pixels  # noqa: E402

CAM, HALF_X = "DTOTR2", 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    a = ap.parse_args()
    runs = a.runs or sorted(p.stem for p in (XT / "daq2npz" / "out").glob("E3*_1*.npz") if "zpz" not in p.stem)
    out = REPO / "results" / "stageG" / "anchor" / "energy_profiles"
    out.mkdir(parents=True, exist_ok=True)
    for name in runs:
        if (out / f"{name}.npz").exists():
            continue
        with np.load(XT / "daq2npz" / "out" / f"{name}.npz", allow_pickle=True) as f:
            names = [str(n) for n in f["states_scalar_feature_names"]]
            com_x = f["states_scalar"][:, names.index("dtotr2_com_x_mm")].astype(float)
        run = DAQRun(str(XT / name))
        assert run.N == len(com_x), (name, run.N, len(com_x))
        bg = run.get_background(CAM).astype(np.float64)
        ny, nx = bg.shape
        px = run.pixel_mm(CAM)
        x0, y0 = run.oriented_origin_mm(CAM)
        stride = max(1, run.N // ARTIFACT_SAMPLE_MAX)
        artifact = camera_artifact_map(np.asarray([fr for ind, fr, _, _ in run.iter_frames(CAM) if ind % stride == 0 and fr is not None]))
        prof = np.full((run.N, ny), np.nan, np.float32)
        prof_cut = np.full((run.N, ny), np.nan, np.float32)
        for ind, frame, _, _ in run.iter_frames(CAM):
            if frame is None or not np.isfinite(com_x[ind]):
                continue
            f = repair_pixels(frame.astype(np.float64) - bg, artifact)
            f = repair_pixels(f, (frame > HOT_PIX_THRESHOLD) & ~artifact)
            c = int(round((com_x[ind] - x0) / px - 0.5))
            w = f[:, max(0, c - HALF_X):min(nx, c + HALF_X)]
            prof[ind] = w.sum(1)
            prof_cut[ind] = np.where(w < NOISE_THRESHOLD, 0.0, w).sum(1)
        np.savez_compressed(out / f"{name}.npz", prof=prof, prof_cut=prof_cut, y_mm=y0 + (np.arange(ny) + 0.5) * px)
        ok = np.isfinite(prof[:, 0])
        print(f"{name}: {ok.sum()} / {run.N} shots, {ny} rows; light above the cut / all light (median) "
              f"{np.median(prof_cut[ok].sum(1) / prof[ok].sum(1)):.2f}", flush=True)


if __name__ == "__main__":
    main()
