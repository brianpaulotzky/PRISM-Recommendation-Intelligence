"""Chronological learning-to-rank, sequential preferences and exposure re-ranking."""
import argparse,json
from pathlib import Path
import numpy as np
from prism import load,split,rank,metrics,KS
from phase2 import genres,svd_factors,list_quality
from phase3 import Catalog

FEATURES=("popularity","item_cf","svd","long_genre","recent_genre","recent_cf","transition","cold_item")
QUOTAS=(0,.1,.2,.3)
LAMBDAS=(0.,.15,.3)

def scale(x,mask):
    x=np.asarray(x,float);v=x[~mask]
    if not len(v):return np.zeros_like(x)
    span=v.max()-v.min()
    return (x-v.min())/span if span>1e-12 else np.zeros_like(x)

class Features:
    def __init__(self,fit,metadata):
        self.c=Catalog(fit,metadata);c=self.c
        # Train-only co-occurrence and rank-16 factorization, restricted to known movies.
        a=c.p.T@c.p;den=np.sqrt(c.pop[:,None]*c.pop[None,:])
        self.sim=np.divide(a,den,out=np.zeros_like(a),where=den>0)*a/(a+10)
        np.fill_diagonal(self.sim,0)
        self.v=svd_factors(c.p.astype(float),16)
        self.recent=np.zeros_like(c.p);self.last=[];self.trans=np.zeros_like(a)
        for u in c.users:
            j=c.ui[u];history=fit[(fit[:,0]==u)&(fit[:,2]>=4)]
            if not len(history):self.last.append(np.array([],int));continue
            times=np.unique(history[:,3]);end=times[-1]
            for _,i,_,t in history:
                self.recent[j,c.ii[i]]=2**(-(end-t)/(14*86400))
            # No artificial order inside ties; aggregate adjacent positive timestamp groups.
            groups=[np.array([c.ii[i] for i in history[history[:,3]==t,1]],int) for t in times]
            for prev,nxt in zip(groups[:-1],groups[1:]):
                self.trans[np.ix_(prev,nxt)]+=1/(len(prev)*len(nxt))
            self.last.append(groups[-1])
        self.trans/=np.maximum(1,self.trans.sum(1,keepdims=True))
    def matrix(self,j):
        c=self.c;mask=c.seen[j];p=c.p[j];r=self.recent[j]
        trans=self.trans[self.last[j]].mean(0) if len(self.last[j]) else np.zeros(len(c.items))
        raw=[np.log1p(c.pop),p@self.sim,(p@self.v)@self.v.T,c.g@c.profile[j],
             c.g@((r@c.g)/max(1,r.sum())),r@self.sim,trans,(~c.known).astype(float)]
        return np.stack([scale(v,mask) for v in raw],axis=1)

def queries(feat,holdout):
    c=feat.c
    for u in np.unique(holdout[:,0]):
        if u not in c.ui:continue
        j=c.ui[u]
        target={c.ii[i] for _,i,r,_ in holdout[holdout[:,0]==u] if r>=4 and i in c.ii and not c.seen[j,c.ii[i]]}
        if target:yield j,target

def pair_data(feat,holdout,seed=42):
    rng=np.random.default_rng(seed);diff=[]
    for j,target in queries(feat,holdout):
        x=feat.matrix(j);c=feat.c
        observed=holdout[(holdout[:,0]==c.users[j]) & (holdout[:,2]<4),1]
        explicit=np.array([c.ii[i] for i in observed if i in c.ii],int)
        mask=c.seen[j].copy();mask[list(target)]=True
        candidates=np.flatnonzero(~mask)
        if not len(candidates):continue
        for i in sorted(target):
            # A blend of actual low-rated and unobserved candidates; unobserved != proven disliked.
            neg=rng.choice(candidates,size=5,replace=len(candidates)<5)
            if len(explicit):neg=np.r_[neg,rng.choice(explicit)]
            diff.extend(x[i]-x[neg])
    return np.array(diff)

def fit_pairwise(diffs,reg=.04,steps=600):
    # Optimize log(1 + exp(-w·(x_positive-x_negative))) with L2 penalty.
    w=np.zeros(diffs.shape[1])
    for _ in range(steps):
        z=diffs@w;p=1/(1+np.exp(np.clip(z,-40,40)))
        w+=.3*((p[:,None]*diffs).mean(0)-reg*w)
    return w

def rerank(scores,seen,known,genre,k,quota=0.,lam=0.):
    candidates=np.flatnonzero(~seen)
    if not len(candidates):return np.array([],int)
    target=min(int(round(k*quota)),int((~known[candidates]).sum()))
    selected=[];used_cold=0;work=scale(scores,seen);available=~seen.copy()
    maxsim=np.zeros(len(scores))
    for step in range(min(k,len(candidates))):
        allowed=available.copy()
        if k-step<=target-used_cold and np.any(allowed & ~known):allowed &= ~known
        utility=work-lam*maxsim
        i=rank(utility,~allowed,1)[0]
        selected.append(i);available[i]=False;used_cold+=int(not known[i])
        maxsim=np.maximum(maxsim,genre@genre[i])
    return np.array(selected)

def evaluate(feat,holdout,w,policies):
    c=feat.c;agg={};coverage={};counts={"all":0,"warm":0,"cold":0};positives={k:0 for k in counts}
    exposure={};slotcounts={}
    for j,target in queries(feat,holdout):
        x=feat.matrix(j);learned=x@w
        # Cache full-catalog relevance vectors per user. Baselines share identical candidates.
        targets={"all":target,"warm":{i for i in target if c.known[i]},"cold":{i for i in target if not c.known[i]}}
        for cohort,rel in targets.items():
            if rel:counts[cohort]+=1;positives[cohort]+=len(rel)
        for k in KS:
            lists={"Popularity":rank(x[:,0],c.seen[j],k),
                "SVD":rank(x[:,2],c.seen[j],k),
                "Recent sequence":rank(.45*x[:,4]+.35*x[:,5]+.2*x[:,6],c.seen[j],k),
                "Pairwise ranker":rank(learned,c.seen[j],k)}
            for name,q,lam in policies:
                lists[name]=rerank(learned,c.seen[j],c.known,c.g,k,q,lam)
            for name,rec in lists.items():
                key=(name,str(k));exposure.setdefault(key,[]).append(float((~c.known[rec]).mean()))
                slotcounts.setdefault(key,[]).append(int((~c.known[rec]).sum()))
                for cohort,rel in targets.items():
                    if not rel:continue
                    z=(name,str(k),cohort);agg.setdefault(z,[]).append({**metrics(rec,rel,k),**list_quality(rec,c.g,c.pop)})
                    coverage.setdefault(z,set()).update(rec.tolist())
    out={}
    for (name,k,cohort),vals in agg.items():
        metrics_mean={m:float(np.mean([v[m] for v in vals])) for m in vals[0]}
        metrics_mean["coverage"]=len(coverage[name,k,cohort])/len(c.items)
        out.setdefault(name,{}).setdefault(k,{})[cohort]=metrics_mean
    for name,byk in out.items():
        for k,cohorts in byk.items():
            cohorts["cold_exposure"]=float(np.mean(exposure[name,k]))
            cohorts["mean_cold_slots"]=float(np.mean(slotcounts[name,k]))
    return {"users":counts,"positives":positives,"catalog":len(c.items),"unknown_items":int((~c.known).sum()),"models":out}

def policies():
    return [(f"Quota {int(q*100)}% / MMR {l:g}",q,l) for q in QUOTAS for l in LAMBDAS if q or l]

def choose(validation):
    # Select only from earlier windows. Require >=95% of ranker's all-target NDCG.
    options=[name for name,_,_ in policies()]+["Pairwise ranker"]
    stats={}
    for name in options:
        full=np.mean([v["models"][name]["10"]["all"]["ndcg"] for v in validation])
        cold=np.mean([v["models"][name]["10"]["cold"]["recall"] for v in validation])
        stats[name]={"mean_all_ndcg":float(full),"mean_cold_recall":float(cold)}
    threshold=.95*stats["Pairwise ranker"]["mean_all_ndcg"]
    winner=max((n for n in options if stats[n]["mean_all_ndcg"]>=threshold),key=lambda n:(stats[n]["mean_cold_recall"],stats[n]["mean_all_ndcg"]))
    return winner,stats,float(threshold)

def benchmark(rows,sha,metadata):
    positions=(.4,.5,.6,.7,.8);times=np.sort(rows[:,3]);cuts={p:int(times[int(len(times)*p)]) for p in positions}
    diffs=[]
    for start,end in ((.4,.5),(.5,.6)):
        f=Features(rows[rows[:,3]<cuts[start]],metadata)
        diff=pair_data(f,rows[(rows[:,3]>=cuts[start])&(rows[:,3]<cuts[end])])
        diffs.append(diff)
    w=fit_pairwise(np.vstack(diffs))
    validation=[]
    for start,end in ((.6,.7),(.7,.8)):
        f=Features(rows[rows[:,3]<cuts[start]],metadata)
        res=evaluate(f,rows[(rows[:,3]>=cuts[start])&(rows[:,3]<cuts[end])],w,policies())
        validation.append(res)
    winner,stats,threshold=choose(validation)
    train,test,cut=split(rows);final=evaluate(Features(train,metadata),test,w,policies())
    return {"dataset":"MovieLens 100K","sha256":sha,"cutoffs":{str(k):v for k,v in cuts.items()},"pairwise_pairs":sum(map(len,diffs)),
        "features":list(FEATURES),"weights":w.tolist(),"selection":{"policy":winner,"ndcg_floor":threshold,"validation":stats},
        "validation_windows":[{"start":cuts[a],"end":cuts[b],"users":v["users"],"positives":v["positives"],"models_at_10":{n:{"all_ndcg":k["10"]["all"]["ndcg"],"cold_recall":k["10"]["cold"]["recall"],"cold_exposure":k["10"]["cold_exposure"]} for n,k in v["models"].items()}} for (a,b),v in zip(((.6,.7),(.7,.8)),validation)],"test":final}

def main():
    a=argparse.ArgumentParser();a.add_argument("--data",default="data/ml-100k.zip");a.add_argument("--output",default="docs/phase4.json");args=a.parse_args()
    rows,sha=load(args.data);d=benchmark(rows,sha,genres(args.data));Path(args.output).write_text(json.dumps(d,indent=2)+"\n")
    print("Pairs",d["pairwise_pairs"],"selection",d["selection"]["policy"],"weights",dict(zip(d["features"],d["weights"])))
    t=d["test"];print(t["users"],t["positives"],t["unknown_items"])
    for name,k in t["models"].items():
        a=k["10"];print(name,"all NDCG",round(a["all"]["ndcg"],5),"warm NDCG",round(a["warm"]["ndcg"],5),"cold recall",round(a["cold"]["recall"],5),"cold exposure",round(a["cold_exposure"],5),"diversity",round(a["all"]["genre_diversity"],5))
if __name__=="__main__":main()
