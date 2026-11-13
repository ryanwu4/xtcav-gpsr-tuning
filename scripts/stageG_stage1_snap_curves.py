"""Step scaling in physical numbers (Ryan 11-12): the scored snapshots of runs trained with --save-every-n-epochs,
one line per snapshot (held-out injector points, beams compared at XTCAVF; "scan" = rank correlation along the E331
L2 scans).   python scripts/stageG_stage1_snap_curves.py [tags ...] -> results/stageG/stage1/snap_curves.txt
"""
import glob
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "stageG" / "stage1"
S = OUT / "surrogate"


def row(d):
    h, e = d["sets"]["holdout"], d["sets"]["e331"]
    r = lambda k: f"{h[k]['spearman']:+.2f}"
    return (f"spacing {h['bunch_spacing']['rms']:5.1f} um | lengths {100 * h['drive_sigma_z']['rel_rms']:3.0f} / {100 * h['witness_sigma_z']['rel_rms']:3.0f} % | "
            f"x offset {h['x_offset']['rms']:5.0f} um, rank {r('x_offset')}, scan {e['x_offset']['scan_spearman']:+.2f} | y offset rank {r('y_offset')} | "
            f"x size drive {100 * h['drive_sigma_x']['rel_rms']:3.0f} %, rank {r('drive_sigma_x')}, scan {e['drive_sigma_x']['scan_spearman']:+.2f}; witness {100 * h['witness_sigma_x']['rel_rms']:3.0f} %, rank {r('witness_sigma_x')} | "
            f"y size rank {r('drive_sigma_y')} / {r('witness_sigma_y')} | x core emittance {100 * h['drive_core_emit_x']['rel_rms']:3.0f} %, rank {r('drive_core_emit_x')}; "
            f"{100 * h['witness_core_emit_x']['rel_rms']:3.0f} %, rank {r('witness_core_emit_x')}")


def main():
    tags = sys.argv[1:] or sorted({re.match(r"(.+)_snap\d+", Path(f).stem).group(1) for f in glob.glob(str(S / "*_snap*.json"))})
    L = []
    for t in tags:
        d0 = json.loads((S / f"{t}.json").read_text()) if (S / f"{t}.json").exists() else None
        snaps = sorted(glob.glob(str(S / f"{t}_snap*.json")))
        if not snaps: continue
        n = json.loads(Path(snaps[0]).read_text())["n_train_rows"]; spe = -(-n // 64)
        L.append(f"== {t} ({n:,} training rows, {spe} steps per epoch)")
        for f in snaps:
            ep = int(re.search(r"snap(\d+)", f).group(1)) + 1
            L.append(f"  epoch {ep:5d} ({ep * spe:6,d} steps): " + row(json.loads(Path(f).read_text())))
        if d0:
            L.append("  final, averaged weights     : " + row(d0))
        im = S / f"{t}_images.json"
        if im.exists():
            s = json.loads(im.read_text())["summary"]
            L.append(f"  image error against Bmad on the E331 steps {s['tv_sur_bmad']:.2f}, image x rms {s['xrms_sur_over_bmad']:.2f}x Bmad's, separation error {s['sep_err_um_rms']:.0f} um")
    (OUT / "snap_curves.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
