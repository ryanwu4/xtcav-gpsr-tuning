"""One table for several Bmad probes of fitted E331 states, with intervals (docs/stageG_log.md 11-18 17:52, 21:00).

Reads data/<probe>/score.json (stageF_score_bmad_probe.py; point "fit", state "fitted") and prints per probe the median
over its scan steps of
  Bmad vs measured     image distance of the Bmad image to the measured one          (tv_bmad_fit)
  surrogate vs Bmad    image distance between the surrogate's and Bmad's image       (tv_cnf_bmad_fit)
  surrogate vs meas.   image distance of the surrogate's image to the measured one   (tv_cnf_fit)
  separation           Bmad / measured energy-gated drive-witness separation
  witness / drive band Bmad / measured time width of the low- / high-energy band of the image (resolution included)
  time rms             Bmad / measured time rms of the whole image
  drive charge share   of the Bmad beam at the TCAV (tagged particles)
each with a 95 % interval from resampling the DAQ runs (2000 draws; the steps of one run are not independent). Then the
paired differences against the first probe over the common (run, step) rows, mean and the same run-bootstrap interval:
a difference whose interval contains 0 is not resolved.

  python scripts/stageG_efb_probe_report.py s2e_efb_probe_E331_under s2e_efb_probe_E331_corr0 ...
-> results/stageG/anchor/probe_report.txt (or --out)
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
COLS = (("Bmad vs measured", lambda r: r["tv_bmad_fit"]),
        ("surrogate vs Bmad", lambda r: r["tv_cnf_bmad_fit"]),
        ("surrogate vs meas.", lambda r: r["tv_cnf_fit"]),
        ("separation", lambda r: r["sep_bmad_fit"] / r["sep_meas_um"]),
        ("witness band", lambda r: r["band_xrms_bmad_fit"][0] / r["band_xrms_real"][0]),
        ("drive band", lambda r: r["band_xrms_bmad_fit"][1] / r["band_xrms_real"][1]),
        ("time rms", lambda r: r["xrms_bmad_fit"] / r["xrms_real"]),
        ("drive charge share", lambda r: r["q_drive_nC"] / (r["q_drive_nC"] + r["q_witness_nC"])))


def load(probe):
    d = json.loads((REPO / "data" / probe / "score.json").read_text())
    rows = [r for r in d["rows"] if r["point"] == "fit"]
    return {(r["run"], r["step"]): np.array([f(r) for _, f in COLS], float) for r in rows}


def run_boot(keys, vals, stat, n=2000, seed=0):
    """95 % interval of stat(vals) under resampling of the runs (keys = (run, step))."""
    runs = sorted({k[0] for k in keys})
    by = {q: vals[[i for i, k in enumerate(keys) if k[0] == q]] for q in runs}
    rng = np.random.default_rng(seed)
    out = np.array([stat(np.concatenate([by[runs[j]] for j in rng.integers(0, len(runs), len(runs))])) for _ in range(n)])
    return np.nanpercentile(out, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", nargs="+")
    ap.add_argument("--out", default="results/stageG/anchor/probe_report.txt")
    a = ap.parse_args()
    med, mean = (lambda v: np.nanmedian(v, 0)), (lambda v: np.nanmean(v, 0))
    data = {p: load(p) for p in a.probes}
    w = 24
    head = f"{'':38s}" + "".join(f"{c:>{w}s}" for c, _ in COLS)
    lines = ["Bmad probes of fitted E331 states: median over the scan steps [95 % interval, runs resampled]", head]
    for p, d in data.items():
        keys = sorted(d)
        v = np.array([d[k] for k in keys])
        m, (lo, hi) = med(v), run_boot(keys, v, med)
        lines.append(f"{p[len('s2e_efb_probe_E331_'):] if p.startswith('s2e_efb_probe_E331_') else p:30s} n {len(keys):4d} "
                     + "".join(f"{f'{m[j]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]':>{w}s}" for j in range(len(COLS))))
    ref = a.probes[0]
    lines += ["", f"paired differences against {ref} (this probe minus it) over the common rows: mean [95 % interval, runs resampled]; * = interval excludes 0", head]
    for p, d in data.items():
        if p == ref:
            continue
        keys = sorted(set(d) & set(data[ref]))
        v = np.array([d[k] - data[ref][k] for k in keys])
        m, (lo, hi) = mean(v), run_boot(keys, v, mean)
        lines.append(f"{p[len('s2e_efb_probe_E331_'):] if p.startswith('s2e_efb_probe_E331_') else p:30s} n {len(keys):4d} "
                     + "".join(f"{f'{m[j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}]' + ('*' if lo[j] * hi[j] > 0 else ' '):>{w}s}" for j in range(len(COLS))))
    txt = "\n".join(lines)
    print(txt)
    (REPO / a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
