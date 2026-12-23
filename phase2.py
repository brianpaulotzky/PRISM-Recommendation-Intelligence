"""Phase 2: chronological model selection and cold-start onboarding."""
import argparse
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from prism import load, split, rank, metrics, KS

def genres(path):
    with zipfile.ZipFile(path) as z:
        lines=z.read("ml-100k/u.item").decode("latin-1").splitlines()
    return {int(p[0]):np.array(p[-19:],dtype=float) for p in [line.split("|") for line in lines]}

def svd_factors(p,dim,seed=42):
    # Deterministic randomized SVD using only fit-period interactions.
    rng=np.random.default_rng(seed)
    q,_=np.linalg.qr(p @ rng.standard_normal((p.shape[1],dim+8)))
    for _ in range(2):
        q,_=np.linalg.qr(p @ (p.T @ q))
    _,_,vt=np.linalg.svd(q.T @ p,full_matrices=False)
    return vt[:dim].T

def fold_als(y,positive,alpha=20.,reg=.1):
    selected=y[np.flatnonzero(positive)]
    a=y.T@y+alpha*(selected.T@selected)+reg*np.eye(y.shape[1])
    b=(1+alpha)*selected.sum(axis=0)
    return np.linalg.solve(a,b)

def als_factors(p,dim,seed=42,epochs=8):
    rng=np.random.default_rng(seed)
    y=rng.normal(0,.1,(p.shape[1],dim))
    for _ in range(epochs):
        x=np.stack([fold_als(y,v) for v in p])
        y=np.stack([fold_als(x,v) for v in p.T])
    return y

def norm(x):
    span=x.max()-x.min()
    return (x-x.min())/span if span>0 else np.zeros_like(x)

class Models:
    def __init__(self,fit,metadata,dimensions=(16,32)):
        self.users=np.unique(fit[:,0]);self.items=np.unique(fit[:,1])
        self.ui={u:j for j,u in enumerate(self.users)};self.ii={i:j for j,i in enumerate(self.items)}
        self.seen=np.zeros((len(self.users),len(self.items)),bool)
        self.p=np.zeros_like(self.seen,dtype=float)
        for u,i,r,_ in fit:
            j,k=self.ui[u],self.ii[i]
            self.seen[j,k]=True
            self.p[j,k]=r>=4
        self.pop=self.p.sum(axis=0)
        c=self.p.T@self.p
        den=np.sqrt(self.pop[:,None]*self.pop[None,:])
        self.sim=np.divide(c,den,out=np.zeros_like(c),where=den>0)*c/(c+10)
        np.fill_diagonal(self.sim,0)
        g=np.stack([metadata[i] for i in self.items])
        g=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True))
        self.genre=g
        self.svd={d:svd_factors(self.p,d) for d in dimensions}
        self.als={d:als_factors(self.p,d) for d in dimensions}
    def profile(self,history):
        seen=np.zeros(len(self.items),bool);p=np.zeros(len(self.items))
        for _,i,r,_ in history:
            if i in self.ii:
                j=self.ii[i];seen[j]=True;p[j]=r>=4
        return seen,p
    def scores(self,p,svd_dims,als_dims,weights):
        cf=p@self.sim
        tie=1e-9*norm(self.pop)
        if not p.any():
            return {m:self.pop for m in ["Popularity","Item cosine CF",*[f"SVD-{d}" for d in svd_dims],*[f"ALS-{d}" for d in als_dims],"Genre content",*[f"Hybrid-{w}" for w in weights]]}
        genre=(p@self.genre)@self.genre.T
        answers={"Popularity":self.pop,"Item cosine CF":cf+tie,"Genre content":genre+tie}
        for d in svd_dims:
            v=self.svd[d];answers[f"SVD-{d}"]=(p@v)@v.T+tie
        for d in als_dims:
            v=self.als[d];answers[f"ALS-{d}"]=v@fold_als(v,p)+tie
        for w in weights:
            answers[f"Hybrid-{w}"]=w*norm(cf)+(1-w)*norm(genre)+tie
        return answers

def list_quality(recs,genre,pop):
    # Laplace smoothing avoids infinite self-information for zero-positive items.
    novelty=float((-np.log2((pop[recs]+1)/(pop.sum()+len(pop)))).mean())
    if len(recs)<2:return {"novelty_bits":novelty,"genre_diversity":0.}
    vectors=genre[recs]
    sim=vectors@vectors.T
    upper=np.triu_indices(len(recs),1)
    return {"novelty_bits":novelty,"genre_diversity":float(np.clip(1-sim[upper],0,1).mean())}

def evaluate(m,holdout,kind,dims,als_dims,weights):
    acc={};cover={};eligible=0;positives=0;onboard_events=0
    for u in np.unique(holdout[:,0]):
        rows=holdout[holdout[:,0]==u]
        known=u in m.ui
        if kind=="warm" and not known:continue
        if kind!="warm" and known:continue
        if kind=="warm":
            j=m.ui[u];seen=m.seen[j];p=m.p[j];future=rows
        elif kind=="cold_zero":
            seen,p=m.profile(rows[:0]);future=rows
        else:
            # Entire timestamp ties included in onboarding, no test-time peeking.
            if len(rows)<=5:continue
            t=np.sort(rows[:,3])[4];history=rows[rows[:,3]<=t];future=rows[rows[:,3]>t]
            seen,p=m.profile(history)
        targets={m.ii[i] for _,i,r,_ in future if r>=4 and i in m.ii and not seen[m.ii[i]]}
        if not targets:continue
        eligible+=1;positives+=len(targets)
        if kind=="cold_onboard":onboard_events+=len(history)
        scores=m.scores(p,dims,als_dims,weights)
        if kind=="cold_zero":scores={"Popularity zero-history":m.pop}
        for name,score in scores.items():
            rec=rank(score,seen,max(KS))
            for k in KS:
                key=(name,str(k))
                acc.setdefault(key,[]).append({**metrics(rec,targets,k),**list_quality(rec[:k],m.genre,m.pop)});cover.setdefault(key,set()).update(rec[:k])
    results={}
    for (name,k),records in acc.items():
        result={x:float(np.mean([r[x] for r in records])) for x in records[0]}
        result["coverage"]=len(cover[name,k])/len(m.items)
        results.setdefault(name,{})[k]=result
    return {"users":eligible,"positives":positives,"mean_onboarding_ratings":onboard_events/eligible if eligible else 0,"models":results}

def benchmark(rows,sha,metadata):
    train,test,cutoff=split(rows)
    vcut=int(np.sort(rows[:,3])[int(len(rows)*.6)])
    fit=rows[rows[:,3]<vcut];val=rows[(rows[:,3]>=vcut)&(rows[:,3]<cutoff)]
    dims=(16,32);weights=(.25,.5,.75)
    vm=Models(fit,metadata,dims)
    validation=evaluate(vm,val,"warm",dims,dims,weights)
    def best(prefix):
        opts=[(k,v["10"]["ndcg"]) for k,v in validation["models"].items() if k.startswith(prefix)]
        return max(opts,key=lambda p:(p[1],p[0]))[0]
    sd=int(best("SVD-").split("-")[1]);ad=int(best("ALS-").split("-")[1]);w=float(best("Hybrid-").split("-")[1])
    m=Models(train,metadata,tuple(sorted({sd,ad})))
    cohorts={kind:evaluate(m,test,kind,(sd,),(ad,),(w,)) for kind in ("warm","cold_zero","cold_onboard")}
    return {"dataset":"MovieLens 100K","sha256":sha,"validation_cutoff":vcut,"test_cutoff":cutoff,"fit_rows":len(fit),"validation_rows":len(val),"train_rows":len(train),"test_rows":len(test),"selection":{"svd_rank":sd,"als_rank":ad,"hybrid_cf_weight":w},"validation":validation,"cohorts":cohorts}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="data/ml-100k.zip");ap.add_argument("--output",default="docs/phase2.json")
    a=ap.parse_args();rows,sha=load(a.data);result=benchmark(rows,sha,genres(a.data))
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
    print("Validation choice:",result["selection"])
    for kind,cohort in result["cohorts"].items():
        print(kind,cohort["users"],"users",cohort["positives"],"positives",cohort["mean_onboarding_ratings"],"onboard")
        for m,v in cohort["models"].items():print(m, {k:round(v["10"][k],5) for k in ("ndcg","recall","precision","coverage","hit_rate")})

if __name__=="__main__":main()
