# Usage (CPU): CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/stageE_pairing_check.py [stride]
# Written before HYP became per-session: it scores against the target slots as built, so after the fix
# "E300 pairing" = the slots run_stageE_fit now uses for E331 is the REVERSED column. Kept as the record.
"""E331 pairing test with a state that never saw E331: the E300_w2 best state (shared knobs, blur,
transfer correction) at the E331 base settings (charge 2150 pC, logged delay, readback L1, BC14-anchored
L2, gain 1). Score each E331 target against the model slot of the current (E300) pairing and of the
reversed pairing."""
import json, sys, numpy as np, torch
sys.path.insert(0,"/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/scripts"); import run_stageE_fit as E
def main():
    torch.set_num_threads(16)
    fit=json.load(open("results/stageE/fits/E300_w2.json")); E.MODEL=fit["model"]; E.RUN_GAIN=fit["run_gain"]
    best=min(fit["fits"],key=lambda f:f["final_img_loss"])
    stride=int(sys.argv[1]) if len(sys.argv)>1 else 3
    with torch.no_grad():
        _,_,models,tgts,metas,_=E.make_models(["E300","E331"],"A","win","cpu",seed=0)
        E.load_state(models[:1],best["state"])
        m0,m=models
        m0.delta_sess_raw.copy_(m0.delta_raw); m.delta_sess_raw.zero_()
        t,meta=tgts[1],metas[1]
        rows=list(range(0,m.base.shape[0],stride)); res={}
        for lo in range(0,len(rows),E.CHUNK):
            r=rows[lo:lo+E.CHUNK]; imgs,_,_=m.forward_full(rows=r); tg=t["images"][:,r]
            for k in range(len(r)):
                for s in (0,1):
                    if float(tg[s,k].sum())>0:
                        d=res.setdefault(meta[r[k]]["run"],[[],[]])
                        d[0].append(float((imgs[s,k]-tg[s,k]).abs().sum())); d[1].append(float((imgs[1-s,k]-tg[s,k]).abs().sum()))
    allc,allo=[],[]
    for run,(c,o) in res.items():
        allc+=c; allo+=o
        print(f"E331/{run}: E300 pairing TV {np.mean(c):.3f}, reversed pairing TV {np.mean(o):.3f} (n {len(c)}); other better on {np.mean(np.array(o)<np.array(c))*100:.0f}% of images", flush=True)
    print(f"ALL: current {np.mean(allc):.3f}, other {np.mean(allo):.3f}; other better on {np.mean(np.array(allo)<np.array(allc))*100:.0f}% of {len(allc)} images")
if __name__=="__main__": main()
