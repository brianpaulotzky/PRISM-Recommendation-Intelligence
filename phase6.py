"""Contextual bandit policy selection, with explicitly synthetic feedback."""
import argparse,json
from pathlib import Path
import numpy as np
from prism import load,split,metrics
from phase2 import genres,list_quality
from phase4 import Features,queries,rerank,scale
from phase5 import tiers,interval,TIERS

ARMS=("Reference","Mid discovery","Tail discovery","Diverse")
POLICIES=("Reference","Uniform random","Epsilon greedy","UCB1","Thompson sampling","LinUCB")
ROUNDS=2500
SEEDS=tuple(range(100,120))
STEP=250

def slates(f,j,w):
    c=f.c;mask=c.seen[j];tier=tiers(c.known,c.pop);score=scale(f.matrix(j)@w,mask)
    return [rerank(score+bonus,mask,c.known,c.g,10,.1,lam) for bonus,lam in
            ((0.,0.),(.5*(tier==1),0.),(.5*(tier==0),0.),(0.,.15))]

def historical(f,hold,w):
    c=f.c;out={a:[] for a in ARMS}
    for j,rel in queries(f,hold):
        cold={i for i in rel if not c.known[i]}
        for a,r in zip(ARMS,slates(f,j,w)):
            out[a].append((metrics(r,rel,10)["ndcg"],metrics(r,cold,10)["recall"] if cold else np.nan))
    return {a:{"ndcg":float(np.mean(np.array(v)[:,0])),"cold_recall":float(np.nanmean(np.array(v)[:,1])),
               "users":len(v)} for a,v in out.items()}

def historical_gate(windows):
    by={a:{k:float(np.mean([v[a][k] for v in windows])) for k in ("ndcg","cold_recall")} for a in ARMS}
    floors={k:by["Reference"][k]*factor for k,factor in (("ndcg",.95),("cold_recall",.9))}
    allowed=[i for i,a in enumerate(ARMS) if all(by[a][k]>=v-1e-12 for k,v in floors.items())]
    return by,floors,allowed

def contexts(f,w):
    c=f.c;tier=tiers(c.known,c.pop);x=[];shares=[]
    for j in range(len(c.users)):
        head=float(c.p[j,tier==2].sum()/max(1,c.p[j].sum()))
        activity=float(np.log1p(c.seen[j].sum())/np.log1p(c.seen.sum(1).max()))
        sl=slates(f,j,w);row=[];sh=[]
        for rec in sl:
            exposure=np.bincount(tier[rec],minlength=4)/len(rec)
            affinity=float((c.g[rec]@c.profile[j]).mean())
            diversity=list_quality(rec,c.g,c.pop)["genre_diversity"]
            row.append([1.,head,activity,affinity,exposure[0],exposure[1],diversity])
            sh.append(exposure)
        x.append(row);shares.append(sh)
    return np.array(x),np.array(shares)

def probabilities(x,drift=False):
    # Explicit simulator, not a model calibrated to conversion or click logs.
    _,head,activity,affinity,tail,mid,diversity=np.moveaxis(x,-1,0)
    # Reward depends on authentic pre-cutoff user/slate features plus hypothetical
    # arm-by-context effects. After drift, discovery becomes more valuable.
    bias=np.array([.035,0.,-.025,.0])
    interaction=np.stack([.15*(head[...,0]-.5),.17*(.5-head[...,1]),.27*(.55-head[...,2]),.12*(activity[...,3]-.5)],axis=-1)
    if drift:
        bias=np.array([-.07,.065,.095,.015])
        interaction=np.stack([.08*(head[...,0]-.5),.19*(.5-head[...,1]),.26*(.55-head[...,2]),.09*(activity[...,3]-.5)],axis=-1)
    return np.clip(.16+.12*affinity+.055*diversity+.04*activity+.03*mid+.02*tail+bias+interaction,.01,.99)

class Learner:
    def __init__(self,name,allowed,d,seed):
        self.name=name;self.allowed=np.array(allowed);self.rng=np.random.default_rng(seed)
        self.n=np.zeros(len(ARMS),int);self.s=np.zeros(len(ARMS))
        self.inv=np.tile(np.eye(d)[None,:,:],(len(ARMS),1,1));self.b=np.zeros((len(ARMS),d))
    def choose(self,x):
        a=self.allowed
        if self.name=="Reference":return 0
        if self.name=="Uniform random":return int(self.rng.choice(a))
        if self.name in ("Epsilon greedy","UCB1"):
            untried=a[self.n[a]==0]
            if len(untried):return int(untried[0])
            if self.name=="Epsilon greedy" and self.rng.random()<.1:return int(self.rng.choice(a))
            score=self.s[a]/self.n[a]
            if self.name=="UCB1":score=score+np.sqrt(2*np.log(self.n.sum())/self.n[a])
        elif self.name=="Thompson sampling":
            score=self.rng.beta(1+self.s[a],1+self.n[a]-self.s[a])
        elif self.name=="LinUCB":
            xa=x[a];inv=self.inv[a]
            score=np.einsum('ai,aij,aj->a',xa,inv,self.b[a])+.45*np.sqrt(np.maximum(0,np.einsum('ai,aij,aj->a',xa,inv,xa)))
        else:raise ValueError(self.name)
        return int(a[np.argmax(score)])
    def update(self,a,x,r):
        self.n[a]+=1;self.s[a]+=r
        if self.name=="LinUCB":
            v=self.inv[a]@x
            self.inv[a]-=np.outer(v,v)/(1+x@v)
            self.b[a]+=r*x

def simulate(x,shares,allowed,scenario,seed,rounds=ROUNDS,step=STEP):
    rng=np.random.default_rng(seed)
    users=rng.integers(len(x),size=rounds)
    uniforms=rng.random((rounds,len(ARMS)))
    p1=probabilities(x);p2=probabilities(x,True)
    probs=p1[users].copy()
    if scenario=="Drift":probs[rounds//2:]=p2[users[rounds//2:]]
    best=probs[:,allowed].max(1)
    outcomes=uniforms<probs
    results={}
    for i,name in enumerate(POLICIES):
        learner=Learner(name,allowed,x.shape[-1],seed*101+i)
        rewards=[];regret=[];exposures=[];expected=[]
        for t,u in enumerate(users):
            a=learner.choose(x[u]);r=int(outcomes[t,a]);learner.update(a,x[u,a],r)
            rewards.append(r);regret.append(best[t]-probs[t,a]);expected.append(probs[t,a]);exposures.append(shares[u,a])
        reward=np.array(rewards);reg=np.array(regret);exp=np.array(exposures)
        checkpoints=list(range(step,rounds+1,step))
        if not checkpoints or checkpoints[-1]!=rounds:checkpoints.append(rounds)
        results[name]={"reward":float(reward.mean()),"expected_reward":float(np.mean(expected)),
                       "regret":float(reg.sum()),"post_reward":float(reward[rounds//2:].mean()),
                       "exposure":exp.mean(0).tolist(),"arm_share":(learner.n/rounds).tolist(),
                       "curve_reward":[int(reward[:t].sum()) for t in checkpoints],
                       "curve_regret":[float(reg[:t].sum()) for t in checkpoints]}
    return results

def aggregate(runs):
    out={}
    for name in POLICIES:
        values=[r[name] for r in runs]
        v={k:float(np.mean([a[k] for a in values])) for k in ("reward","expected_reward","regret","post_reward")}
        for k in ("exposure","arm_share","curve_reward","curve_regret"):v[k]=np.mean([a[k] for a in values],axis=0).tolist()
        v["paired_reward_vs_reference"]=interval([r[name]["reward"]-r["Reference"]["reward"] for r in runs])
        v["run_reward_interval"]=interval([a["reward"] for a in values])
        out[name]=v
    return out

def benchmark(rows,sha,metadata,p4):
    if p4["sha256"]!=sha:raise ValueError("Dataset mismatch")
    w=np.array(p4["weights"]);cuts={float(k):v for k,v in p4["cutoffs"].items()}
    windows=[historical(Features(rows[rows[:,3]<cuts[a]],metadata),rows[(rows[:,3]>=cuts[a])&(rows[:,3]<cuts[b])],w) for a,b in ((.6,.7),(.7,.8))]
    stats,floors,allowed=historical_gate(windows)
    train,test,cut=split(rows);f=Features(train,metadata)
    final=historical(f,test,w)
    x,shares=contexts(f,w)
    scenarios={}
    for scenario in ("Stationary","Drift"):
        scenarios[scenario]={}
        for regime,eligible in (("All arms",list(range(len(ARMS)))),("Validation gated",allowed)):
            scenarios[scenario][regime]=aggregate([simulate(x,shares,eligible,scenario,s) for s in SEEDS])
            print(scenario,regime,[(n,round(v["reward"],4),round(v["regret"],2)) for n,v in scenarios[scenario][regime].items()],flush=True)
    return {"dataset":"MovieLens 100K train-only context; synthetic Bernoulli feedback","sha256":sha,"cutoff":cut,
            "simulated":True,"context_users":len(x),"rounds_per_seed":ROUNDS,"seeds":list(SEEDS),"drift_round":ROUNDS//2,
            "checkpoints":list(range(STEP,ROUNDS+1,STEP)),"arms":list(ARMS),"tiers":list(TIERS),
            "validation":{"windows":windows,"means":stats,"floors":floors,"eligible":[ARMS[i] for i in allowed]},
            "historical_test":final,"scenarios":scenarios}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ml-100k.zip");p.add_argument("--phase4",default="docs/phase4.json");p.add_argument("--output",default="docs/phase6.json");a=p.parse_args()
    rows,sha=load(a.data);d=benchmark(rows,sha,genres(a.data),json.loads(Path(a.phase4).read_text()))
    Path(a.output).write_text(json.dumps(d,indent=2)+"\n");print("Validation eligible:",d["validation"]["eligible"],flush=True)
if __name__=="__main__":main()
