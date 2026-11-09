"""Stage G (Ryan 11-08: is the surrogate image normalized like the measured one?): the measured targets zero every pixel
below 35 counts per shot (deployed preprocessing), the forward model does not. Applies that cut, as a fraction of the
run's median frame counts, to the cached gallery and Bmad-check renders (results/stageG/notebook/renders.npz) and reports
the mass below it, the image error to the measured image before and after, and the streak / energy rms. CPU only.
  python scripts/stageG_threshold_check.py
"""
import numpy as np, json, glob
z = np.load("results/stageG/notebook/renders.npz")
def tot_counts(run):
    f = glob.glob(f"results/stageE/{run}/targets_rowref_*_streak0.6.npz") or glob.glob(f"results/stageD3/*{run}*streak0.6*.npz") or glob.glob(f"results/**/{run}*/targets*streak0.6.npz", recursive=True)
    p = json.loads(str(np.load(f[0], allow_pickle=True)["provenance"]))
    return p["dead_frame_counts_floor"] / p["min_counts_frac"], p["noise_threshold"], f[0]
def xrms(img):  # streak (column) axis rms, px
    w = img.sum(0); x = np.arange(len(w)); m = (w * x).sum() / w.sum(); return np.sqrt((w * (x - m) ** 2).sum() / w.sum())
def yrms(img):
    w = img.sum(1); x = np.arange(len(w)); m = (w * x).sum() / w.sum(); return np.sqrt((w * (x - m) ** 2).sum() / w.sum())
def cut(img, tau):
    c = np.where(img < tau, 0.0, img); return c / c.sum()
labels = {"g0": "Stage E fit", "g1": "widebox, bounded", "g2": "old-frame scratch, free", "g3": "BC20 MFFF", "g4": "scratch MFFF", "g5": "no fit",
          "b0": "old-frame fitted (fc)", "b1": "BC20 MFFF fitted (gb)", "b2": "scratch MFFF fitted (gs)"}
for run in ("16022", "16029", "15673"):
    try: T, thr, path = tot_counts(run)
    except Exception as e: print(run, "no counts", e); continue
    tau = thr / T
    sess = "E300" if run == "15673" else "E331"
    real = z[f"real_{sess}_{run}"] if f"real_{sess}_{run}" in z.files else z[f"b0_real_{run}"]
    print(f"\n{sess} {run}: median frame {T:.3g} counts, threshold {thr} -> {tau:.2e} of unit sum ({tau*real.size:.1f}x the mean pixel); "
          f"real: mass in pixels below it {100*real[real<tau].sum():.1f} %, streak rms {xrms(real):.1f} px, energy rms {yrms(real):.1f} px")
    for k in sorted(set(f.split('_')[0] for f in z.files if f.startswith(('g', 'b')))):
        for src in ("", "cnf_", "bmad_"):
            key = f"{k}_{sess}_{run}" if k.startswith("g") else f"{k}_{src}{run}"
            if k.startswith("g") and src: continue
            if k.startswith("b") and not src: continue
            if key not in z.files: continue
            im = z[key]; c = cut(im, tau)
            print(f"  {labels[k]:26s} {src[:-1] if src else 'surrogate':9s}: below threshold {100*im[im<tau].sum():5.1f} %;"
                  f" TV to real {np.abs(im-real).sum():.3f} -> {np.abs(c-real).sum():.3f} after the cut; "
                  f"streak rms {xrms(im):5.1f} -> {xrms(c):5.1f} px, energy rms {yrms(im):5.1f} -> {yrms(c):5.1f}")
