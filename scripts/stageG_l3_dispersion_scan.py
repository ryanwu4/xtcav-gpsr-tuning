"""The 04-30 12:02 L3 dispersion measurement (Dispersion GUI, BC14 energy stepped by +-50 MeV, 300 shots) re-read from
its raw BPM file, as a check on the shot-jitter dispersion estimates of 05-01 (docs/stageG_log.md 11-18 17:02).

Files fetched with to_srv01/from_srv01_orbit.sh into XTCAV_analysis/F2_orbit/2026/4/30/:
  260430120042_10Hz.csv            one row per PV (X, Y, TMIT of 42 BPMs, BC14 801 .. LI19 801), 300 shots
  dispersion_L3_260430120042.pkl   the GUI's result (plain dict of numpy arrays; read with a numpy-only unpickler)
Energy reference: BPM 14801 (design dispersion -437.36 mm). Per BPM the linear term of a quadratic fit of X, Y against
the relative energy at BC14, times E_local / 4.5 GeV = the local dispersion (energy offset carried unchanged).

Prints
  1. local dispersion per BPM, beside the GUI's stored r16 / r36 (these are the local dispersion times the reference
     BPM's energy in GeV: -1968 mm at BPM 14801 against the design -437 mm)
  2. the BC14 BPMs against the same quantity from the E331 / E300 shot jitter (a scan-against-jitter check)
  3. the vertical dispersion at the end of L3, normalised by sqrt(design beta_y), against the sector-20 BPM values
     from the 05-01 jitter (results/stageG/anchor/screen_dispersion_jitter.json)
-> results/stageG/anchor/l3_dispersion_scan_260430.txt
"""
import json
import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
XT = REPO.parent / "XTCAV_analysis"
DIR = XT / "F2_orbit" / "2026" / "4" / "30"
ETA_801, E_REF = -437.36, 4500.0
# design beta_y [m] (FACET2-S2E 361671f); LI19 501-701 are not in the lattice
BETA_Y = {"LI18:BPMS:501": 51.2, "LI18:BPMS:601": 14.5, "LI18:BPMS:701": 36.4, "LI18:BPMS:801": 10.7, "LI18:BPMS:901": 45.7,
          "LI19:BPMS:201": 12.7, "LI19:BPMS:301": 47.6,
          "BPMS_LI20_3156_Y": 15.9, "BPMS_LI20_3218_Y": 28.8, "BPMS_LI20_3265_Y": 58.9, "BPMS_LI20_3315_Y": 135.4}


class NumpyOnly(pickle.Unpickler):
    OK = {("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def jitter_slope(col):
    """Median over the E331 runs, and the two E300 runs, of d(col) / d(relative energy at BC14) [mm] from shot jitter."""
    out = {}
    for p in sorted((XT / "daq2npz" / "out").glob("E3*_1????.npz")):
        with np.load(p, allow_pickle=True) as f:
            names = [str(n) for n in f["states_scalar_feature_names"]]
            ss, step = f["states_scalar"].astype(float), f["step"]
        x, v = ss[:, names.index("BPMS_LI14_801_X")], ss[:, names.index(col)]
        a, b = [], []
        for k in np.unique(step):
            m = (step == k) & np.isfinite(x) & np.isfinite(v)
            if m.sum() >= 8:
                a.append(x[m] - np.median(x[m])); b.append(v[m] - np.median(v[m]))
        a, b = np.concatenate(a), np.concatenate(b)
        keep = (np.abs(a) < 4 * 1.4826 * np.median(np.abs(a))) & (np.abs(b) < 4 * 1.4826 * np.median(np.abs(b)))
        out[p.stem] = np.mean(a[keep] * b[keep]) / np.mean(a[keep] ** 2) * ETA_801
    e331 = np.array([v for k, v in out.items() if k.startswith("E331")])
    return np.median(e331), e331.min(), e331.max(), [v for k, v in out.items() if k.startswith("E300")]


def main():
    L = (DIR / "260430120042_10Hz.csv").read_text().split("\n")
    hdr = L[1].lstrip("# ").split(",")
    D = dict(zip(hdr, np.array([[float(v) for v in l.split(",")] for l in L[2:] if l.strip()])))
    gui = NumpyOnly(open(DIR / "dispersion_L3_260430120042.pkl", "rb")).load()
    devs = [str(n) for n in gui["inp"]["bpmdevs"]]
    pz, r16, r36 = (np.asarray(gui["out"][k], float) for k in ("bpm_pz", "r16", "r36"))
    delta = D["BPMS:LI14:801:X"] / ETA_801
    lines = [f"04-30 12:02 L3 energy scan: relative energy at BC14 {100 * delta.min():+.2f} .. {100 * delta.max():+.2f} % ({E_REF * np.ptp(delta):.0f} MeV peak to peak), 300 shots",
             "BPM             E [GeV]   local dispersion x / y [mm]    GUI r16 / r36 [mm]   GUI / local"]
    local = {}
    for i, dev in enumerate(devs):
        name = ":".join(("BPMS", dev.split(":")[0], dev.split(":")[2])) if dev.startswith("LI") else dev
        X, Y, T = D[name + ":X"], D[name + ":Y"], D[name + ":TMIT"]
        m = np.isfinite(X) & np.isfinite(Y) & (T > 0.5 * np.nanmedian(D["BPMS:LI14:801:TMIT"]))
        if m.sum() < 100:
            lines.append(f"{dev:14s}  no beam reading")
            continue
        ex, ey = (np.polyfit(delta[m], v[m], 2)[1] * pz[i] / E_REF for v in (X, Y))
        local[dev] = (ex, ey)
        lines.append(f"{dev:14s} {pz[i] / 1e3:6.2f}      {ex:8.1f} / {ey:7.1f}            {r16[i]:8.1f} / {r36[i]:7.1f}      {r16[i] / ex:5.2f} / {r36[i] / ey:5.2f}")
    lines.append("")
    lines.append("BC14 BPMs, d / d(relative energy at BC14) [mm]: scan 04-30 | shot jitter 05-01 (median of the E331 runs, range) | E300 runs")
    for col, dev, j in (("BPMS_LI14_801_Y", "BPMS:LI14:801", 1), ("BPMS_LI14_891_X", "BPMS:LI14:891", 0), ("BPMS_LI14_891_Y", "BPMS:LI14:891", 1),
                        ("BPMS_LI14_901_X", "LI14:BPMS:901", 0), ("BPMS_LI14_901_Y", "LI14:BPMS:901", 1)):
        med, lo, hi, e300 = jitter_slope(col)
        lines.append(f"  {col:17s} {local[dev][j]:+6.1f} | {med:+6.1f} ({lo:+.1f} .. {hi:+.1f}) | " + ", ".join(f"{v:+.1f}" for v in e300))
    lines.append("")
    lines.append("vertical dispersion / sqrt(design beta_y) [mm / sqrt(m)]")
    lines.append("  end of L3, scan 04-30:    " + ", ".join(f"{d.split(':')[0][2:]}-{d.split(':')[2]} {local[d][1] / np.sqrt(b):+.2f}" for d, b in BETA_Y.items() if d in local))
    jit = json.loads((REPO / "results" / "stageG" / "anchor" / "screen_dispersion_jitter.json").read_text())
    s20 = {c: np.median([v[c][0] for k, v in jit.items() if k.startswith("E331_1") and c in v]) for c in BETA_Y if c.startswith("BPMS_LI20")}
    lines.append("  sector 20, jitter 05-01:  " + ", ".join(f"{c[10:-2]} {v / np.sqrt(BETA_Y[c]):+.2f} ({v:+.1f} mm)" for c, v in s20.items()))
    txt = "\n".join(lines)
    print(txt)
    (REPO / "results" / "stageG" / "anchor" / "l3_dispersion_scan_260430.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
