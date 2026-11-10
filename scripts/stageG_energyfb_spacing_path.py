"""Median drive-witness z spacing (witness - drive centroid, um), drive / witness rms sigma_z (um) and the bunches'
energy difference along the line, twin (s2e_probe_E331_gs, gs_reset) vs feedback frame (s2e_efb2_E331_prior)."""
import json, glob, numpy as np
from pathlib import Path
def load(p, point=None):
    out = {}
    for f in glob.glob(f"data/{p}/sample_*.json"):
        d = json.loads(Path(f).read_text())
        if not d.get("success", True) or (point and d.get("injector_point", {}) and False): pass
        out[d["idx"]] = d
    return out
T, F = load("s2e_probe_E331_gs"), load("s2e_efb2_E331_prior")
man = json.loads(Path("data/s2e_efb2_E331_prior/manifest.json").read_text())
rows = man["rows"] if isinstance(man, dict) and "rows" in man else man
# pair by idx: efb2 rows are the gs probe's gs_reset rows
src = {r["idx"]: r.get("source_idx", r["idx"]) for r in rows} if isinstance(rows, list) else {}
order = ["ENDDL10", "BC11CBEG", "BL11356", "ENDL2F", "BEGBC14_1", "BL14888", "ENDL3F_2", "BEGBC20", "S1EL#1", "S2EL#1", "S2ER#1", "S1ER#1", "IM2452", "BL20_4", "MFFF", "XTCAVF", "PENT"]
def q(d, e, k):
    s = d["specs"].get(e)
    return np.nan if not s or k not in s or s[k] is None else float(s[k])
print(f"{'element':10s} | spacing twin   fb | drive sz twin   fb | wit sz twin   fb | E_w - E_d (MeV) twin  fb")
ks = [i for i in F if src.get(i, i) in T]
print("paired rows", len(ks))
for e in order:
    v = {}
    for name, D, kk in (("t", T, [src.get(i, i) for i in ks]), ("f", F, ks)):
        sp = np.array([1e6 * (q(D[i], e, "PWitness_zCentroid") - q(D[i], e, "PDrive_zCentroid")) for i in kk])
        dz = np.array([1e6 * q(D[i], e, "sigma_z_rms_drive") for i in kk]); wz = np.array([1e6 * q(D[i], e, "sigma_z_rms_witness") for i in kk])
        de = np.array([1e-6 * (q(D[i], e, "PWitness_median_energy") - q(D[i], e, "PDrive_median_energy")) for i in kk])
        v[name] = [np.nanmedian(a) if np.isfinite(a).any() else np.nan for a in (sp, dz, wz, de)]
    t, f = v["t"], v["f"]
    print(f"{e:10s} | {t[0]:9.1f} {f[0]:7.1f} | {t[1]:9.1f} {f[1]:6.1f} | {t[2]:8.1f} {f[2]:6.1f} | {t[3]:9.2f} {f[3]:7.2f}")
