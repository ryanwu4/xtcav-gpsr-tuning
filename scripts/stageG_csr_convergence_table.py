"""CSR convergence test table: the two E331 steps across the macroparticle / CSR-bin variants (data/s2e_csrconv_*).
  python scripts/stageG_csr_convergence_table.py -> results/stageG/pilot/csr_convergence.txt"""
import json
from pathlib import Path

XG = Path(__file__).resolve().parents[1]
V = ["n50k_b40", "n50k_b160", "n100k_b40", "n1e6_b40", "n1e6_b160", "n1e6_b320"]
Q = [("XTCAVF", "bunchSpacing", 1e6, "spacing um", "{:7.1f}"), ("XTCAVF", "sigma_z_rms_drive", 1e6, "drive sz um", "{:6.1f}"),
     ("XTCAVF", "sigma_z_rms_witness", 1e6, "wit sz um", "{:6.1f}"), ("XTCAVF", "PDrive_sigmaSI90_energy", 1e-6, "drive dE90 MeV", "{:6.2f}"),
     ("XTCAVF", "PWitness_sigmaSI90_energy", 1e-6, "wit dE90 MeV", "{:6.2f}"), ("XTCAVF", "PDrive_norm_emit_x", 1e6, "drive ex um", "{:6.2f}"),
     ("XTCAVF", "PDrive_norm_emit_y", 1e6, "drive ey um", "{:6.2f}"), ("XTCAVF", "PWitness_norm_emit_x", 1e6, "wit ex um", "{:6.2f}"),
     ("XTCAVF", "PWitness_norm_emit_y", 1e6, "wit ey um", "{:6.2f}"), ("BL14888", "bunchSpacing", 1e6, "BC14 exit spacing", "{:7.1f}"),
     ("BL14888", "sigma_z_rms_witness", 1e6, "BC14 exit wit sz", "{:6.1f}"), ("BL14888", "PWitness_sigmaSI90_energy", 1e-6, "BC14 exit wit dE90", "{:6.2f}"),
     ("XTCAVF", "transmission_total", 1, "transmission", "{:.4f}")]
out = []
for idx, name in ((249, "16021 step 44 (mid-scan)"), (296, "16024 step 33 (strongly compressed at BC14)")):
    D = {}
    for v in V:
        f = XG / "data" / f"s2e_csrconv_{v}" / f"sample_{idx:05d}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if d.get("success"):
                D[v] = d
    out.append(f"== {name}; variants done: {', '.join(D)}")
    out.append(f"{'quantity':20s} " + " ".join(f"{v:>10s}" for v in D))
    for ele, k, sc, lab, fmt in Q:
        out.append(f"{lab:20s} " + " ".join(f"{fmt.format(D[v]['specs'][ele][k] * sc):>10s}" if D[v]["specs"].get(ele, {}).get(k) is not None else f"{'-':>10s}" for v in D))
    out.append(f"{'wall min':20s} " + " ".join(f"{D[v]['wall_s'] / 60:10.0f}" for v in D))
txt = "\n".join(out)
(XG / "results" / "stageG" / "pilot" / "csr_convergence.txt").write_text(txt + "\n")
print(txt)
