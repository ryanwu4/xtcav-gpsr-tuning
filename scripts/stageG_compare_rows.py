"""Point-by-point comparison of one row between two runs (same row, different tracking set-ups).
  python scripts/stageG_compare_rows.py <run A> <run B> <idx> [label A] [label B]"""
import json
import sys

ra, rb, idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
la, lb = (sys.argv[4:6] + [ra, rb])[:2] if len(sys.argv) >= 6 else (ra, rb)
A = json.load(open(f"data/{ra}/sample_{idx:05d}.json")); B = json.load(open(f"data/{rb}/sample_{idx:05d}.json"))
a, b = A["specs"], B["specs"]
print(f"row {idx}: A = {la} (success {A.get('success')}, {A.get('wall_s', 0) / 60:.0f} min), B = {lb} (success {B.get('success')}, {B.get('wall_s', 0) / 60:.0f} min)")
K = [("mean_energy_eV", 1e-6, "E MeV", "{:9.2f}"), ("transmission_total", 1, "T", "{:.4f}"), ("sigma_z_rms_drive", 1e6, "drive sz", "{:7.2f}"),
     ("sigma_z_rms_witness", 1e6, "wit sz", "{:7.2f}"), ("bunchSpacing", 1e6, "spacing", "{:8.2f}"), ("PDrive_norm_emit_x", 1e6, "d ex", "{:6.2f}"),
     ("PDrive_norm_emit_y", 1e6, "d ey", "{:5.2f}"), ("PWitness_norm_emit_x", 1e6, "w ex", "{:6.2f}"), ("PWitness_norm_emit_y", 1e6, "w ey", "{:5.2f}"),
     ("mean_x_m", 1e3, "x mm", "{:+.3f}")]
print("point     " + " | ".join(f"{k[2]} A / B" for k in K))
for e in ["PR10571", "ENDDL10", "BC11CBEG", "BL11356", "ENDL2F", "BL14888", "BEGBC20", "S1EL#1", "S2EL#1", "S2ER#1", "S1ER#1", "IM2452", "MFFF", "XTCAVF", "PENT"]:
    if e in a and e in b:
        print(f"{e:9s} " + " | ".join(f.format(a[e][k] * sc) + " / " + f.format(b[e][k] * sc) for k, sc, _, f in K if a[e].get(k) is not None and b[e].get(k) is not None))
for e in ("PR10571", "BEGBC20", "MFFF", "PENT"):
    if e in a and e in b:
        print(f"{e} BMAG A / B:", {k.replace("PDrive", "d").replace("PWitness", "w"): (round(a[e][k], 3), round(b[e][k], 3)) for k in a[e]
                                    if "BMAG" in k and isinstance(a[e][k], float) and isinstance(b[e].get(k), float)})
