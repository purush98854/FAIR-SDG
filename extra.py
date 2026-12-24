import sys,json; sys.path.insert(0,'.')
from fairsdg import *
import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'results'))
from scipy.stats import spearmanr
res={}; rng=np.random.default_rng(0)
def egi_w(y,s,p,Glab,w,nmin):
    best=0
    for a,l in Glab.items():
        df=gstats(y,s,p,l,nmin); g=gaps(df)
        if g is None: continue
        best=max(best,w[0]*g["EOG"]+w[1]*g["FPG"]+w[2]*g["AUG"]+w[3]*g["CAG"])
    return best
settings={"default(w=.25,n=50)":((.25,)*4,50),"n_min=30":((.25,)*4,30),"n_min=100":((.25,)*4,100),"w_TPR-heavy":((.4,.2,.2,.2),50),"w_calib-heavy":((.2,.2,.2,.4),50),"w_AUROC-only":((0,0,1,0),50)}
for tn in ["E2","E1","H1"]:
    T=TASKS[tn](); res[tn]={}
    # bootstrap + permutation on GBM seed 0 ; sensitivity on all models seeds 0-4
    y,s,p,idx=run_config(T,"GBM","attr",0); G=Glab_at(T,idx); n=len(y)
    bs=[]
    for b in range(200):
        i=rng.integers(0,n,n)
        if len(np.unique(y[i]))<2: continue
        r=evaluate(y[i],s[i],p[i],{k:v[i] for k,v in G.items()},T["inter"]); bs.append([r["auroc_all"],r["EGI_m"],r["EGI_i"],r["WGUR_m"],r["WGUR_i"]])
    bs=np.array(bs,dtype=float); res[tn]["boot"]={k:[float(np.nanpercentile(bs[:,j],2.5)),float(np.nanmedian(bs[:,j])),float(np.nanpercentile(bs[:,j],97.5))] for j,k in enumerate(["auroc","EGI_m","EGI_i","WGUR_m","WGUR_i"])}
    pm=[];pi=[]
    for b in range(200):
        perm=rng.permutation(n); Gp={k:v[perm] for k,v in G.items()}
        r=evaluate(y,s,p,Gp,T["inter"]); pm.append(r["EGI_m"]); pi.append(r["EGI_i"])
    res[tn]["perm"]={"EGI_m":[float(np.nanmedian(pm)),float(np.nanpercentile(pm,95))],"EGI_i":[float(np.nanmedian(pi)),float(np.nanpercentile(pi,95))]}
    sens={k:{} for k in settings}
    for model in ["LR","RF","GBM","MLP"]:
        acc={k:[] for k in settings}
        for seed in range(5):
            y,s,p,idx=run_config(T,model,"attr",seed); G=Glab_at(T,idx)
            for k,(w,nm) in settings.items(): acc[k].append(egi_w(y,s,p,G,w,nm))
        for k in settings: sens[k][model]=float(np.mean(acc[k]))
    res[tn]["sens"]=sens
    d=list(sens["default(w=.25,n=50)"].values())
    res[tn]["sens_rho"]={k:float(spearmanr(d,list(v.values()))[0]) for k,v in sens.items()}
    print(tn,"done",flush=True); json.dump(res,open("extra.json","w"),indent=1)
