# Usage: PYTHONPATH=src CUDA_VISIBLE_DEVICES= python scripts/stageE_compression_scan.py OUT.json 16021,16022  (CPU)
"""Model vs real streak length (image x-rms, time axis) over each E331 run's full L2 scan, with the
A-best state: (i) as fitted, (ii) pure BC14 anchor (L2 shift 0, gain 1)."""
import json, sys, numpy as np, torch
sys.path.insert(0,"/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/scripts"); import run_stageE_fit as E
def xrms(im):
    p=im.sum(-2); x=torch.arange(p.shape[-1],dtype=p.dtype); w=p.sum(-1,keepdim=True).clamp_min(1e-30)
    c=(p*x).sum(-1,keepdim=True)/w; return torch.sqrt((p*(x-c)**2).sum(-1,keepdim=True)/w).squeeze(-1)
def main():
    torch.set_num_threads(16)
    fit=json.load(open("results/stageE/fits/E300+E331_A_w2.json")); E.MODEL=fit["model"]; E.RUN_GAIN=fit["run_gain"]
    best=min(fit["fits"],key=lambda f:f["final_img_loss"])
    runs=sys.argv[2].split(",")
    out={}
    with torch.no_grad():
        _,_,models,tgts,metas,_=E.make_models(fit["sessions"],fit["variant"],"full","cpu",seed=best["seed"]); E.load_state(models,best["state"])
        m,t,meta=models[1],tgts[1],metas[1]
        fitted=(m.l2_shift_deg.clone(), m.l2_gain_m1.clone())
        for run in runs:
            idx=[i for i,q in enumerate(meta) if q["run"]==run]
            s=0 if float(t["images"][0,idx].sum())>0 else 1
            res={"scan":[meta[i]["scan_deg"] for i in idx],"slot":s,"real":xrms(t["images"][s,idx]).tolist()}
            for lab,(sh,g) in {"fitted":fitted,"anchor":(torch.zeros_like(fitted[0]),torch.zeros_like(fitted[1]))}.items():
                m.l2_shift_deg.copy_(sh); m.l2_gain_m1.copy_(g)
                v=[]
                for lo in range(0,len(idx),12):
                    imgs,_,_=m.forward_full(rows=idx[lo:lo+12]); v+=xrms(imgs[s]).tolist()
                res[lab]=v
            out[run]=res
            r=np.array(res["real"]); a=np.array(res["anchor"]); f=np.array(res["fitted"]); sv=np.array(res["scan"])
            print(f"{run} slot{s}: real min at scan {sv[np.argmin(r)]:+.2f} ({r.min():.1f} px), model-anchor min at {sv[np.argmin(a)]:+.2f} ({a.min():.1f} px), fitted min at {sv[np.argmin(f)]:+.2f}", flush=True)
            for i in range(0,len(sv),4): print(f"   scan {sv[i]:+6.2f}: real {r[i]:5.1f}  anchor {a[i]:5.1f}  fitted {f[i]:5.1f}")
    json.dump(out,open(sys.argv[1],"w"))
if __name__=="__main__":
    main()
