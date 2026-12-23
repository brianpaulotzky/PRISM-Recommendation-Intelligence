"""NumPy neural retrieval and cold-item evaluation on MovieLens 100K."""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
from prism import load, split, rank, metrics, KS
from phase2 import genres, list_quality

class Catalog:
    def __init__(self,fit,metadata):
        self.users=np.unique(fit[:,0]); self.items=np.array(sorted(metadata))
        self.ui={u:i for i,u in enumerate(self.users)};self.ii={i:j for j,i in enumerate(self.items)}
        self.g=np.stack([metadata[i] for i in self.items]).astype(np.float32)
        self.g/=np.maximum(1,np.linalg.norm(self.g,axis=1,keepdims=True))
        self.seen=np.zeros((len(self.users),len(self.items)),bool)
        self.p=np.zeros_like(self.seen,dtype=np.float32)
        for u,i,r,_ in fit:
            a,b=self.ui[u],self.ii[i];self.seen[a,b]=True;self.p[a,b]=r>=4
        self.known=self.seen.any(0);self.pop=self.p.sum(0)
        self.count=self.p.sum(1);self.sums=self.p@self.g
        self.profile=self.sums/np.maximum(1,self.count[:,None])
        self.neg=[np.flatnonzero(self.known & ~s) for s in self.seen]
        self.pairs=np.argwhere(self.p>0)
        self.pairs=self.pairs[[len(self.neg[u])>0 for u,i in self.pairs]]

class Neural:
    def __init__(self,c,kind,seed=42,dim=16,hidden=32):
        self.c=c;self.kind=kind;self.rng=np.random.default_rng(seed);self.dim=dim
        self.w={}
        def init(name,shape,scale=.1):self.w[name]=self.rng.normal(0,scale,shape).astype(np.float32)
        init("ue",(len(c.users)+1,dim));init("ie",(len(c.items)+1,dim))
        self.w["ue"][-1]=0;self.w["ie"][-1]=0
        init("uw",(dim+19,hidden),.12);init("iw",(dim+19,hidden),.12)
        init("uo",(hidden,dim),.12);init("io",(hidden,dim),.12)
        for key in ["ub","ib"]:self.w[key]=np.zeros(hidden,np.float32)
        for key in ["uc","ic"]:self.w[key]=np.zeros(dim,np.float32)
        if kind=="NCF":
            init("mw",(3*dim,hidden),.12);init("mo",(hidden,1),.12);self.w["mb"]=np.zeros(hidden,np.float32)
        self.w["b"]=np.zeros(1,np.float32)
        self.m={k:np.zeros_like(v) for k,v in self.w.items()};self.v={k:np.zeros_like(v) for k,v in self.w.items()};self.step=0
    def tower(self,x,prefix):
        z=x@self.w[prefix+"w"]+self.w[prefix+"b"];h=np.maximum(z,0)
        return h@self.w[prefix+"o"]+self.w[prefix+"c"],h
    def batch(self,u,i,labels,profile,lr=.003):
        W=self.w;n=len(u);g={k:np.zeros_like(v) for k,v in W.items()}
        # Mask ID embeddings for cold-start training; sentinel is fixed zero.
        uid=np.where(self.rng.random(n)<.15,len(self.c.users),u)
        iid=np.where(self.rng.random(n)<.25,len(self.c.items),i)
        ux=np.concatenate([W["ue"][uid],profile],1);ix=np.concatenate([W["ie"][iid],self.c.g[i]],1)
        a,uh=self.tower(ux,"u");b,ih=self.tower(ix,"i")
        if self.kind=="NCF":
            f=np.concatenate([a,b,a*b],1);mh=np.maximum(f@W["mw"]+W["mb"],0)
            logits=(mh@W["mo"]).ravel()+W["b"]
        else:logits=(a*b).sum(1)+W["b"]
        prob=1/(1+np.exp(-np.clip(logits,-30,30)));ds=(prob-labels)/n
        g["b"]=np.array([ds.sum()],np.float32)
        if self.kind=="NCF":
            g["mo"]=mh.T@ds[:,None];dh=(ds[:,None]@W["mo"].T)*(mh>0)
            g["mw"]=f.T@dh;g["mb"]=dh.sum(0);df=dh@W["mw"].T
            da=df[:,:self.dim]+df[:,2*self.dim:]*b
            db=df[:,self.dim:2*self.dim]+df[:,2*self.dim:]*a
        else:da=ds[:,None]*b;db=ds[:,None]*a
        for p,x,h,delta,ids,ek in [("u",ux,uh,da,uid,"ue"),("i",ix,ih,db,iid,"ie")]:
            g[p+"o"]=h.T@delta;g[p+"c"]=delta.sum(0)
            dh=(delta@W[p+"o"].T)*(h>0);g[p+"w"]=x.T@dh;g[p+"b"]=dh.sum(0)
            dx=dh@W[p+"w"].T
            np.add.at(g[ek],ids,dx[:,:self.dim]);g[ek][-1]=0
        self.step+=1
        for k in W:
            self.m[k]=.9*self.m[k]+.1*g[k];self.v[k]=.999*self.v[k]+.001*g[k]**2
            W[k]-=lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)
        return float(np.mean(np.logaddexp(0,logits)-labels*logits))
    def epoch(self):
        loss=[];c=self.c
        for idx in np.array_split(self.rng.permutation(len(c.pairs)),int(np.ceil(len(c.pairs)/512))):
            u,i=c.pairs[idx].T
            neg=np.array([self.rng.choice(c.neg[j]) for j in u])
            # A training target never contributes to its own user profile.
            leave=(c.sums[u]-c.g[i])/np.maximum(1,c.count[u,None]-1)
            loss.append(self.batch(np.r_[u,u],np.r_[i,neg],np.r_[np.ones(len(u),np.float32),np.zeros(len(u),np.float32)],np.vstack([leave,c.profile[u]])))
        return float(np.mean(loss))
    def item_vectors(self):
        ids=np.where(self.c.known,np.arange(len(self.c.items)),len(self.c.items))
        return self.tower(np.c_[self.w["ie"][ids],self.c.g],"i")[0]
    def scores(self,u,items):
        x=np.r_[self.w["ue"][u],self.c.profile[u]][None,:]
        a=self.tower(x,"u")[0][0]
        if self.kind=="NCF":
            f=np.concatenate([np.broadcast_to(a,items.shape),items,items*a],1)
            return (np.maximum(f@self.w["mw"]+self.w["mb"],0)@self.w["mo"]).ravel()+self.w["b"]
        return items@a+self.w["b"]

def evaluate(c,holdout,models,cohort,measure=False):
    acc={};cov={};users=0;positives=0;timings={m:[] for m in models}
    vectors={m:model.item_vectors() for m,model in models.items()}
    for u in np.unique(holdout[:,0]):
        if u not in c.ui:continue
        j=c.ui[u];candidate=c.known if cohort=="warm" else (~c.known if cohort=="cold_only" else np.ones(len(c.items),bool))
        target={c.ii[i] for _,i,r,_ in holdout[holdout[:,0]==u] if r>=4 and i in c.ii and c.known[c.ii[i]]==(cohort=="warm")}
        if not target:continue
        mask=c.seen[j]|~candidate;users+=1;positives+=len(target)
        scores={"Popularity":c.pop,"Genre content":c.g@c.profile[j]}
        for m,model in models.items():
            t=time.perf_counter_ns();score=model.scores(j,vectors[m]);rank(score,mask,20)
            if measure:timings[m].append((time.perf_counter_ns()-t)/1e6)
            scores[m]=score
        for name,score in scores.items():
            rec=rank(score,mask,20)
            for k in KS:
                key=(name,str(k));acc.setdefault(key,[]).append({**metrics(rec,target,k),**list_quality(rec[:k],c.g,c.pop)});cov.setdefault(key,set()).update(rec[:k])
    result={}
    for (name,k),values in acc.items():
        result.setdefault(name,{})[k]={**{key:float(np.mean([v[key] for v in values])) for key in values[0]},"coverage":len(cov[name,k])/int(candidate.sum())}
    latency={m:{"queries":len(v),"p50_ms":float(np.percentile(v,50)),"p95_ms":float(np.percentile(v,95))} for m,v in timings.items() if v}
    return {"users":users,"positives":positives,"candidate_catalog":int(candidate.sum()),"models":result,"latency":latency}

def train(c,val):
    chosen={};history={};models={}
    for m in ("Two-tower","NCF"):
        model=Neural(c,m);history[m]={"loss":[],"validation":{}}
        for epoch in range(1,13):
            history[m]["loss"].append(model.epoch())
            if epoch in (6,12):
                v=evaluate(c,val,{m:model},"warm")["models"][m]["10"]["ndcg"]
                history[m]["validation"][str(epoch)]=v
        chosen[m]=int(max(history[m]["validation"],key=history[m]["validation"].get))
    return chosen,history

def benchmark(rows,sha,metadata):
    pre,test,cut=split(rows);vcut=int(np.sort(rows[:,3])[int(len(rows)*.6)])
    fit=rows[rows[:,3]<vcut];val=rows[(rows[:,3]>=vcut)&(rows[:,3]<cut)]
    chosen,history=train(Catalog(fit,metadata),val)
    c=Catalog(pre,metadata);models={m:Neural(c,m) for m in chosen};loss={}
    for name,model in models.items():
        loss[name]=[model.epoch() for _ in range(chosen[name])]
    cohorts={mode:evaluate(c,test,models,mode,measure=mode=="warm") for mode in ("warm","cold_only","cold_full")}
    vectors=models["Two-tower"].item_vectors();center=vectors-vectors.mean(0)
    _,_,vt=np.linalg.svd(center,full_matrices=False);xy=center@vt[:2].T
    rng=np.random.default_rng(42);sample=rng.choice(len(xy),min(350,len(xy)),replace=False)
    points=[{"x":float(xy[i,0]),"y":float(xy[i,1]),"known":bool(c.known[i])} for i in sample]
    return {"dataset":"MovieLens 100K","sha256":sha,"validation_cutoff":vcut,"test_cutoff":cut,"epochs_selected":chosen,"training_history":history,"final_loss":loss,"cohorts":cohorts,"embedding_sample":points,"latency_environment":{"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,"scope":"single user scoring precomputed item vectors plus rank@20, CPU, warm queries, no network"}}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ml-100k.zip");p.add_argument("--output",default="docs/phase3.json");a=p.parse_args()
    rows,sha=load(a.data);d=benchmark(rows,sha,genres(a.data));Path(a.output).write_text(json.dumps(d,indent=2)+"\n")
    print("Selected epochs",d["epochs_selected"])
    for c,v in d["cohorts"].items():
        print(c,v["users"],v["positives"],v["candidate_catalog"])
        for m,k in v["models"].items():print(m,{x:round(k["10"][x],5) for x in ["ndcg","recall","coverage","hit_rate"]})
        print("Latency",v["latency"])
if __name__=="__main__":main()
