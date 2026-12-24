"""FairSDG benchmark: equity audit of ML models for SDG 3 / SDG 4 tasks."""
import sys, time, json, warnings, itertools
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, roc_curve
warnings.filterwarnings("ignore")
import os
DATA=os.environ.get("FAIRSDG_DATA","data")   # folder holding the four public CSV files (see README)
D1=os.path.join(DATA,"diabetic_data.csv")
NMIN=50; MINCLS=10

# ---------------- tasks ----------------
def load_H1():
    d=pd.read_csv(D1,na_values="?",low_memory=False).sort_values("encounter_id")
    d=d[~d.discharge_disposition_id.isin([11,13,14,19,20,21])]
    d=d.drop_duplicates("patient_nbr",keep="first")
    d=d[d.gender.isin(["Male","Female"])].reset_index(drop=True)
    y=(d.readmitted=="<30").astype(int).values
    agemap={"[0-10)":5,"[10-20)":15,"[20-30)":25,"[30-40)":35,"[40-50)":45,"[50-60)":55,"[60-70)":65,"[70-80)":75,"[80-90)":85,"[90-100)":95}
    X=pd.DataFrame({"age":d.age.map(agemap),"gender":d.gender,"race":d.race.fillna("Unknown")})
    for c in ["time_in_hospital","num_lab_procedures","num_procedures","num_medications","number_outpatient","number_emergency","number_inpatient","number_diagnoses"]: X[c]=d[c]
    for c in ["admission_type_id","discharge_disposition_id","admission_source_id"]: X[c]=d[c].astype(str)
    for c in ["A1Cresult","max_glu_serum","change","diabetesMed","insulin"]: X[c]=d[c].fillna("NA").astype(str)
    X["n_meds_changed"]=d[["metformin","insulin","glipizide","glyburide","pioglitazone","rosiglitazone"]].isin(["Up","Down"]).sum(axis=1)
    src=d.admission_source_id.map(lambda v:"Emergency" if v==7 else ("Referral" if v in (1,2,3) else "Other"))
    G={"race":d.race.where(d.race.isin(["Caucasian","AfricanAmerican","Hispanic","Asian","Other"])),
       "gender":d.gender,
       "age_band":pd.cut(d.age.map(agemap),[0,50,70,100],labels=["<50","50-69","70+"]).astype(object)}
    inter=[("race","gender"),("race","age_band"),("gender","age_band")]
    return dict(name="H1",X=X,y=y,groups=d.patient_nbr.values,G=G,inter=inter,region=src.values,
                prot=["age","gender","race"],sens="race",num_cols=None)
def load_E1():
    s=pd.read_csv(os.path.join(DATA,"studentInfo.csv"))
    y=s.final_result.isin(["Fail","Withdrawn"]).astype(int).values
    X=s.drop(columns=["id_student","final_result"]).copy()
    imd=s.imd_band.replace({"10-20":"10-20%"})
    imd3=imd.map(lambda v:np.nan if pd.isna(v) else ("most deprived (0-30%)" if v in("0-10%","10-20%","20-30%") else ("middle (30-70%)" if v in("30-40%","40-50%","50-60%","60-70%") else "least deprived (70-100%)")))
    age=s.age_band.map({"0-35":"<35","35-55":"35-55","55<=":"55+"})
    G={"gender":s.gender,"disability":s.disability.map({"Y":"disabled","N":"not disabled"}),"age_band":age,"imd_band":imd3,"region":s.region}
    inter=[("gender","imd_band"),("gender","disability"),("imd_band","age_band")]
    return dict(name="E1",X=X,y=y,groups=s.id_student.values,G=G,inter=inter,region=s.region.values,
                prot=["gender","region","highest_education","imd_band","age_band","disability"],sens="imd_band",sens_series=imd3.fillna("Unknown"))
def load_E2():
    m=pd.read_csv(os.path.join(DATA,"student-mat.csv"),sep=None,engine="python");m["subject"]="math"
    p=pd.read_csv(os.path.join(DATA,"student-por.csv"),sep=None,engine="python");p["subject"]="portuguese"
    d=pd.concat([m,p],ignore_index=True)
    key=["school","sex","age","address","famsize","Pstatus","Medu","Fedu","Mjob","Fjob","reason","nursery","internet"]
    grp=d[key].astype(str).agg("|".join,axis=1).values
    y=(d.G3<10).astype(int).values   # positive class = fail (at risk)
    X=d.drop(columns=["G1","G2","G3"]).copy()
    G={"sex":d.sex.map({"F":"female","M":"male"}),"address":d.address.map({"U":"urban","R":"rural"}),
       "age_band":d.age.map(lambda a:"<=16" if a<=16 else ">=17"),"mother_edu":d.Medu.map(lambda v:"low (<=primary)" if v<=2 else "higher")}
    inter=[("sex","address"),("sex","mother_edu"),("address","mother_edu")]
    return dict(name="E2",X=X,y=y,groups=grp,G=G,inter=inter,region=d.school.values,
                prot=["sex","address","age","Medu","Fedu"],sens="sex",sens_series=d.sex.astype(str),cv=True)
TASKS={"H1":load_H1,"E1":load_E1,"E2":load_E2}

# ---------------- metrics ----------------
def ece(y,s,bins=10):
    idx=np.minimum((s*bins).astype(int),bins-1); e=0.0
    for b in range(bins):
        m=idx==b
        if m.any(): e+=m.sum()/len(y)*abs(y[m].mean()-s[m].mean())
    return e
def gstats(y,s,p,lab,nmin=NMIN):
    rows={}
    lab=np.asarray(lab,dtype=object)
    ok=np.array([l is not None and not (isinstance(l,float) and np.isnan(l)) for l in lab])
    for g in pd.unique(lab[ok]):
        m=(lab==g)&ok; n=m.sum(); pos=y[m].sum(); neg=n-pos
        if n<nmin or pos<MINCLS or neg<MINCLS: continue
        rows[g]=dict(n=int(n),SR=p[m].mean(),TPR=p[m&(y==1)].mean(),FPR=p[m&(y==0)].mean(),AUROC=roc_auc_score(y[m],s[m]),ECE=ece(y[m],s[m]))
    return pd.DataFrame(rows).T if rows else pd.DataFrame()
def gaps(df):
    if len(df)<2: return None
    g={k:float(df[k].max()-df[k].min()) for k in ["SR","TPR","FPR","AUROC","ECE"]}
    return dict(DPG=g["SR"],EOG=g["TPR"],FPG=g["FPR"],AUG=g["AUROC"],CAG=g["ECE"],EGI=np.mean([g["TPR"],g["FPR"],g["AUROC"],g["ECE"]]))
def evaluate(y,s,p,Glab,inter,nmin=NMIN,detail=False):
    auc=roc_auc_score(y,s); out={"auroc_all":auc}; det=[]
    for kind,groupings in [("m",[(a,Glab[a]) for a in Glab]),("i",[(a+"x"+b,np.array([None if (x is None or y_ is None or pd.isna(x) or pd.isna(y_)) else f"{x} | {y_}" for x,y_ in zip(Glab[a],Glab[b])],dtype=object)) for a,b in inter])]:
        best=None; minauc=(9,None); comp={k:[] for k in ["DPG","EOG","FPG","AUG","CAG","EGI"]}; per={}
        for nm,lab in groupings:
            df=gstats(y,s,p,lab,nmin)
            if detail and len(df): det.append(df.assign(kind=kind,attr=nm))
            gp=gaps(df)
            if gp is None: continue
            per[nm]=gp["EGI"]
            for k in comp: comp[k].append(gp[k])
            w=df.AUROC.idxmin()
            if df.AUROC.min()<minauc[0]: minauc=(df.AUROC.min(),f"{nm}:{w}")
        for k in comp: out[f"{k}_{kind}"]=max(comp[k]) if comp[k] else np.nan
        out[f"WGUR_{kind}"]=minauc[0]/auc if minauc[1] else np.nan
        out[f"worst_{kind}"]=minauc[1]
        for nm,v in per.items(): out[f"EGI[{nm}]"]=v
    out["EAU"]=auc*(1-out["EGI_m"]) if not np.isnan(out["EGI_m"]) else np.nan
    return (out,pd.concat(det)) if detail else out

# ---------------- models ----------------
def prep(X,drop):
    X=X.drop(columns=[c for c in drop if c in X.columns])
    num=[c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]; cat=[c for c in X.columns if c not in num]
    return X,ColumnTransformer([("n",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),num),
        ("c",make_pipeline(SimpleImputer(strategy="constant",fill_value="NA"),OneHotEncoder(handle_unknown="ignore",min_frequency=20,sparse_output=False)),cat)])
def mk(name,seed):
    return {"LR":lambda:LogisticRegression(C=1.0,max_iter=300),
            "RF":lambda:RandomForestClassifier(100,min_samples_leaf=20,max_depth=14,n_jobs=1,random_state=seed),
            "GBM":lambda:HistGradientBoostingClassifier(max_iter=120,learning_rate=0.08,max_leaf_nodes=15,random_state=seed),
            "MLP":lambda:MLPClassifier((32,),max_iter=60,early_stopping=True,random_state=seed)}[name]()
def youden(y,s):
    f,t,th=roc_curve(y,s); return th[np.argmax(t-f)]
def splits(T,seed,mode="S1"):
    y,g=T["y"],T["groups"]; n=len(y)
    if mode=="S3":
        reg=T["region"]
        for r in pd.unique(reg):
            te=np.where(reg==r)[0]; tr=np.where(reg!=r)[0]
            gss=GroupShuffleSplit(1,test_size=0.15,random_state=seed); a,b=next(gss.split(tr,groups=g[tr]))
            yield tr[a],tr[b],te
    elif T.get("cv"):
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros(n),y,g):
            gss=GroupShuffleSplit(1,test_size=0.15,random_state=seed); a,b=next(gss.split(tr,groups=g[tr]))
            yield tr[a],tr[b],te
    else:
        gss=GroupShuffleSplit(1,test_size=0.30,random_state=seed); tr,rest=next(gss.split(np.zeros(n),groups=g))
        g2=GroupShuffleSplit(1,test_size=0.5,random_state=seed); a,b=next(g2.split(rest,groups=g[rest]))
        yield tr,rest[a],rest[b]
def run_config(T,model,variant,seed,mode="S1"):
    drop=T["prot"] if variant=="noattr" else []
    X,ct=prep(T["X"],drop); y=T["y"]; ys=[];ss=[];ps=[];idx=[]
    for tr,va,te in splits(T,seed,mode):
        pipe=make_pipeline(ct,mk(model,seed)); pipe.fit(X.iloc[tr],y[tr])
        sv=pipe.predict_proba(X.iloc[va])[:,1]; thr=youden(y[va],sv)
        st=pipe.predict_proba(X.iloc[te])[:,1]
        ys.append(y[te]);ss.append(st);ps.append((st>=thr).astype(int));idx.append(te)
    return np.concatenate(ys),np.concatenate(ss),np.concatenate(ps),np.concatenate(idx)
def Glab_at(T,idx): return {k:v.values[idx] if hasattr(v,"values") else np.asarray(v)[idx] for k,v in T["G"].items()}

# ---------------- mitigation (LR base) ----------------
def run_mitig(T,method,seed):
    from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
    from fairlearn.postprocessing import ThresholdOptimizer
    X,ct=prep(T["X"],[]); y=T["y"]
    sens=T["sens_series"].values if "sens_series" in T else T["X"][T["sens"]].values
    ys=[];ss=[];ps=[];idx=[]
    for tr,va,te in splits(T,seed):
        Xtr=ct.fit_transform(X.iloc[tr]);Xva=ct.transform(X.iloc[va]);Xte=ct.transform(X.iloc[te])
        lr=LogisticRegression(max_iter=300)
        if method=="none":
            lr.fit(Xtr,y[tr]); sv=lr.predict_proba(Xva)[:,1]; thr=youden(y[va],sv); st=lr.predict_proba(Xte)[:,1]; p=(st>=thr).astype(int)
        elif method=="reweigh":
            a=pd.Series(sens[tr]); yy=pd.Series(y[tr]); n=len(yy); w=np.ones(n)
            for g_ in a.unique():
                for c in (0,1):
                    m=((a==g_)&(yy==c)).values
                    if m.sum(): w[m]=(a==g_).mean()*(yy==c).mean()/(m.sum()/n)
            lr.fit(Xtr,y[tr],sample_weight=w); sv=lr.predict_proba(Xva)[:,1]; thr=youden(y[va],sv); st=lr.predict_proba(Xte)[:,1]; p=(st>=thr).astype(int)
        elif method=="expgrad":
            eg=ExponentiatedGradient(LogisticRegression(max_iter=300),constraints=EqualizedOdds(difference_bound=0.02),max_iter=25)
            eg.fit(Xtr,y[tr],sensitive_features=sens[tr]); st=eg._pmf_predict(Xte)[:,1]; p=eg.predict(Xte).astype(int)
        elif method=="threshold":
            lr.fit(Xtr,y[tr])
            to=ThresholdOptimizer(estimator=lr,constraints="equalized_odds",objective="balanced_accuracy_score",prefit=True,predict_method="predict_proba")
            to.fit(Xva,y[va],sensitive_features=sens[va]); st=lr.predict_proba(Xte)[:,1]; p=to.predict(Xte,sensitive_features=sens[te],random_state=seed).astype(int)
        ys.append(y[te]);ss.append(st);ps.append(p);idx.append(te)
    return np.concatenate(ys),np.concatenate(ss),np.concatenate(ps),np.concatenate(idx)

if __name__=="__main__":
    which=sys.argv[1]; tasks=sys.argv[2].split(","); nseed=int(sys.argv[3]); out=sys.argv[4]
    rows=[]; dets=[]
    for tn in tasks:
        T=TASKS[tn](); print(tn,len(T["y"]),T["y"].mean(),flush=True)
        t0=time.time()
        if which=="base":
            for model in ["LR","RF","GBM","MLP"]:
                for variant,ns in [("attr",nseed),("noattr",max(3,nseed//2))]:
                    for seed in range(ns):
                        y,s,p,idx=run_config(T,model,variant,seed)
                        want=(seed==0 and variant=="attr")
                        res=evaluate(y,s,p,Glab_at(T,idx),T["inter"],detail=want)
                        r,det=(res if want else (res,None))
                        r.update(task=tn,model=model,variant=variant,seed=seed,split="S1"); rows.append(r)
                        if want: dets.append(det.assign(task=tn,model=model))
                    print(tn,model,variant,round(time.time()-t0),flush=True)
                    pd.DataFrame(rows).to_csv(out,index=False)
        elif which=="s3":
            for model in ["LR","RF","GBM","MLP"]:
                y,s,p,idx=run_config(T,model,"attr",0,"S3")
                r=evaluate(y,s,p,Glab_at(T,idx),T["inter"]); r.update(task=tn,model=model,variant="attr",seed=0,split="S3"); rows.append(r)
                print(tn,model,round(time.time()-t0),flush=True); pd.DataFrame(rows).to_csv(out,index=False)
        elif which=="mitig":
            for method in ["none","reweigh","expgrad","threshold"]:
                for seed in range(nseed):
                    y,s,p,idx=run_mitig(T,method,seed)
                    r=evaluate(y,s,p,Glab_at(T,idx),T["inter"]); r.update(task=tn,model="LR",variant=method,seed=seed,split="S1"); rows.append(r)
                print(tn,method,round(time.time()-t0),flush=True); pd.DataFrame(rows).to_csv(out,index=False)
    if dets: pd.concat(dets).to_csv(out.replace(".csv","_groups.csv"))
