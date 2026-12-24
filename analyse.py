import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results"))
import pandas as pd,numpy as np,json
from scipy.stats import spearmanr,kendalltau,wilcoxon
base=pd.concat([pd.read_csv("base_e2.csv"),pd.read_csv("base_e1.csv"),pd.read_csv("base_h.csv")])
s3=pd.concat([pd.read_csv("s3_a.csv"),pd.read_csv("s3_h.csv")])
mit=pd.concat([pd.read_csv("mitig_a.csv"),pd.read_csv("mitig_h.csv")])
ex=json.load(open("extra.json"))
pd.set_option("display.width",250,"display.max_columns",30)
order=["H1","E1","E2"]; models=["LR","RF","GBM","MLP"]
print("== N runs",base.groupby(["task","variant"]).size().to_dict())
a=base[base.variant=="attr"]
t4=a.groupby(["task","model"])[["auroc_all","WGUR_m","EGI_m","WGUR_i","EGI_i","EOG_m","FPG_m","AUG_m","CAG_m","EAU"]].agg(["mean","std"]).round(3)
print(t4.to_string())
t4.to_csv("t4.csv")
# worst groups (seed 0)
print(a[a.seed==0][["task","model","worst_m","worst_i"]].to_string())
# H1 correlation
for t in order:
    d=base[base.task==t]; r=spearmanr(d.auroc_all,d.WGUR_m); r2=spearmanr(d.auroc_all,d.EGI_m)
    dm=d.groupby(["model","variant"])[["auroc_all","WGUR_m","EGI_m"]].mean(); r3=spearmanr(dm.auroc_all,dm.WGUR_m)
    print("H1corr",t,"run-level rho(AUC,WGUR)=%.2f p=%.3g ; rho(AUC,EGI)=%.2f p=%.3g ; config-level rho(AUC,WGUR)=%.2f"%(r[0],r[1],r2[0],r2[1],r3[0]))
# H2 intersectional vs marginal
rows=[]
for t in order:
    for m in models:
        d=a[(a.task==t)&(a.model==m)]
        w=wilcoxon(d.EGI_i,d.EGI_m); rows.append((t,m,d.EGI_m.mean(),d.EGI_i.mean(),(d.EGI_i>d.EGI_m).mean(),w.pvalue))
h2=pd.DataFrame(rows,columns=["task","model","EGI_m","EGI_i","frac_seeds_i>m","p"]); 
k=len(h2); order_p=h2.p.rank(method="first"); h2["p_holm"]=[min(1,p*(k-r+1)) for p,r in zip(h2.p,order_p)]
print(h2.round(4).to_string()); h2.to_csv("h2.csv",index=False)
print("WGUR_m vs WGUR_i mean", a.groupby("task")[["WGUR_m","WGUR_i"]].mean().round(3).to_dict())
# S3 vs S1
s1=a.groupby(["task","model"])[["auroc_all","EGI_m","WGUR_m","EGI_i","WGUR_i"]].mean()
s3i=s3.set_index(["task","model"])[["auroc_all","EGI_m","WGUR_m","EGI_i","WGUR_i"]]
cmp=s1.join(s3i,lsuffix="_S1",rsuffix="_S3").round(3); print(cmp.to_string()); cmp.to_csv("h3.csv")
# H4 mitigation
mm=mit.groupby(["task","variant"])[["auroc_all","EGI_m","WGUR_m","EAU","EGI_i","WGUR_i"]].agg(["mean","std"]).round(3); print(mm.to_string()); mm.to_csv("t5.csv")
rows=[]
for t in order:
    b=mit[(mit.task==t)&(mit.variant=="none")].set_index("seed")
    for v in ["reweigh","expgrad","threshold"]:
        d=mit[(mit.task==t)&(mit.variant==v)].set_index("seed")
        for met in ["auroc_all","EGI_m","WGUR_m","EGI_i"]:
            diff=(d[met]-b[met]); 
            try: p=wilcoxon(d[met],b[met]).pvalue
            except: p=np.nan
            rows.append((t,v,met,diff.mean(),p))
h4=pd.DataFrame(rows,columns=["task","method","metric","mean_diff","p"]); h4["p_holm"]=(h4.p.rank(method="first").pipe(lambda r:[min(1,p*(len(h4)-rk+1)) for p,rk in zip(h4.p,r)])); print(h4.round(4).to_string()); h4.to_csv("h4.csv",index=False)
# H5
for t in order:
    d=base[base.task==t].groupby(["model","variant"])[["auroc_all","EAU","EGI_m"]].mean()
    print("H5",t,"tau(AUC,EAU)=%.2f"%kendalltau(d.auroc_all,d.EAU)[0], "tau(AUC,-EGI)=%.2f"%kendalltau(d.auroc_all,-d.EGI_m)[0]); print(d.round(3).to_string())
# attr vs noattr (seeds 0-2 paired)
rows=[]
for t in order:
    for m in models:
        x=base[(base.task==t)&(base.model==m)]; xa=x[(x.variant=="attr")&(x.seed<3)].set_index("seed"); xn=x[x.variant=="noattr"].set_index("seed")
        rows.append((t,m,xa.auroc_all.mean(),xn.auroc_all.mean(),xa.EGI_m.mean(),xn.EGI_m.mean(),xa.WGUR_m.mean(),xn.WGUR_m.mean()))
va=pd.DataFrame(rows,columns=["task","model","auc_attr","auc_noattr","egi_attr","egi_noattr","wgur_attr","wgur_noattr"]).round(3); print(va.to_string()); va.to_csv("va.csv",index=False)
print(json.dumps({t:{k:ex[t][k] for k in ["boot","perm","sens_rho"]} for t in order},indent=0))
for t in order: print(t,pd.DataFrame(ex[t]["sens"]).round(3).to_string())
# group-level seed0 GBM
for t,f in [("H1","base_h_groups.csv"),("E1","base_e1_groups.csv"),("E2","base_e2_groups.csv")]:
    g=pd.read_csv(f,index_col=0); g=g[(g.task==t)&(g.model=="GBM")]
    print("##",t); print(g[["kind","attr","n","TPR","FPR","AUROC","ECE"]].round(3).to_string())
