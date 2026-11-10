"""Predicted BC20 pair R56 from the design Taylor map (R56 -7.948 mm, T566 -167.7 mm, Bmad z = -c dt) at each row's
drive / witness energies at BEGBC20 (relative to the design 10.0 GeV): R56_eff = R56 + T566 (d_d + d_w); vs measured."""
import json, glob, numpy as np
from pathlib import Path
R56, T566, E0 = -7.948e-3, -0.16768, 10.0e9
def load(p): return {d["idx"]: d for d in (json.loads(Path(f).read_text()) for f in glob.glob(f"data/{p}/sample_*.json"))}
T, F = load("s2e_probe_E331_gs"), load("s2e_efb2_E331_prior")
g = lambda d, e, k: float(d["specs"][e][k])
for name, D in (("twin", T), ("feedback", F)):
    ks = [i for i in F if i in D]
    dd = np.array([g(D[i], "BEGBC20", "PDrive_median_energy") / E0 - 1 for i in ks])
    dw = np.array([g(D[i], "BEGBC20", "PWitness_median_energy") / E0 - 1 for i in ks])
    ds = np.array([(g(D[i], "IM2452", "PWitness_zCentroid") - g(D[i], "IM2452", "PDrive_zCentroid"))
                   - (g(D[i], "BEGBC20", "PWitness_zCentroid") - g(D[i], "BEGBC20", "PDrive_zCentroid")) for i in ks])
    meas = ds / (dw - dd); pred = -(R56 + T566 * (dd + dw))   # zCentroid sign is opposite to Bmad z
    print(f"{name:9s} drive {100*np.median(dd):+.2f} %  witness {100*np.median(dw):+.2f} % | pair R56 predicted {1e3*np.median(pred):+.2f} mm, measured {1e3*np.median(meas):+.2f} mm")
