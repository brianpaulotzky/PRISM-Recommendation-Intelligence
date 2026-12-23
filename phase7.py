"""Counterfactual and randomized evaluation using synthetic rewards only."""
import argparse,json,math
from pathlib import Path
from statistics import NormalDist
import numpy as np
from prism import load,split
from phase2 import genres
from phase4 import Features
from phase6 import contexts,probabilities
from phase5 import interval

N=4000
SEEDS=tuple(range(700,820))
METHODS=("Direct model","IPS","SNIPS","Doubly robust")
Z=NormalDist().inv_cdf(.975)

def policy(x,threshold):
    """Fixed stochastic candidate, based on training-only head affinity."""
    tail=np.where(x[:,0,1]<=threshold,.75,.25)
    return np.column_stack([1-tail,tail])

def logging_policy(x,threshold,regime):
    low=x[:,0,1]<=threshold
    if regime=="Healthy overlap":tail=np.where(low,.35,.20)
    elif regime=="Weak overlap":tail=np.where(low,.03,.01)
    elif regime=="No support":tail=np.zeros(len(x))
    else:raise ValueError(regime)
    return np.column_stack([1-tail,tail])

def support(pi,mu):
    return not bool(np.any((pi>0)&(mu<=0)))

def log_sample(rng,x,p,mu,n,distribution=None):
    u=rng.choice(len(x),n,p=distribution)
    a=(rng.random(n)<mu[u,1]).astype(int)
    r=(rng.random(n)<p[u,a]).astype(float)
    return u,a,r

def crossfit(x,a,r,reg=1.):
    """Two-fold ridge-based probability model, fit only on opposite logged fold."""
    q=np.zeros((len(a),2));fold=np.arange(len(a))%2
    for i in (0,1):
        train=fold!=i;test=~train
        for arm in (0,1):
            mask=train&(a==arm)
            X=x[mask,arm];y=r[mask]
            coef=np.linalg.solve(X.T@X+reg*np.eye(X.shape[1]),X.T@y)
            q[test,arm]=np.clip(x[test,arm]@coef,0.,1.)
    return q

def estimates(x,a,r,pi,mu):
    if not support(pi,mu):raise ValueError("Target action lacks logging support")
    i=np.arange(len(a));w=pi[i,a]/mu[i,a];q=crossfit(x,a,r)
    direct=np.sum(pi*q,axis=1)
    if w.sum()==0:raise ValueError("No realized target support")
    snips=float(w@r/w.sum())
    values={"Direct model":direct,"IPS":w*r,"SNIPS":snips+w*(r-snips)/w.mean(),
            "Doubly robust":direct+w*(r-q[i,a])}
    out={}
    for name,v in values.items():
        mean=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(len(v)))
        out[name]={"estimate":mean,"low":mean-Z*se,"high":mean+Z*se}
    return out,{"ess":float(w.sum()**2/(w@w)),"max_weight":float(w.max()),"mean_weight":float(w.mean())}

def evaluate(x,p,pi,mu):
    if not support(pi,mu):return {"supported":False,"reason":"Positive target probability for a zero-propensity action"}
    truth=float(np.mean(np.sum(pi*p,axis=1)));records=[];diagnostics=[]
    for seed in SEEDS:
        u,a,r=log_sample(np.random.default_rng(seed),x,p,mu,N)
        out,diag=estimates(x[u],a,r,pi[u],mu[u]);records.append(out);diagnostics.append(diag)
    result={}
    for name in METHODS:
        vals=[v[name] for v in records];err=np.array([v["estimate"]-truth for v in vals])
        result[name]={"mean":float(truth+err.mean()),"bias":float(err.mean()),"rmse":float(np.sqrt(np.mean(err**2))),
                      "coverage":float(np.mean([v["low"]<=truth<=v["high"] for v in vals])),
                      "mean_width":float(np.mean([v["high"]-v["low"] for v in vals])),
                      "first_run":vals[0]}
    return {"supported":True,"truth":truth,"replications":len(SEEDS),"estimators":result,
            "mean_ess":float(np.mean([v["ess"] for v in diagnostics])),"ess_fraction":float(np.mean([v["ess"] for v in diagnostics])/N),
            "max_observed_weight":float(max(v["max_weight"] for v in diagnostics)),"min_propensity":float(mu.min())}

def ab_result(control,treat):
    a,b=np.mean(control),np.mean(treat);delta=b-a
    se=math.sqrt(a*(1-a)/len(control)+b*(1-b)/len(treat))
    pooled=(sum(control)+sum(treat))/(len(control)+len(treat))
    null_se=math.sqrt(pooled*(1-pooled)*(1/len(control)+1/len(treat)))
    z=delta/null_se if null_se else 0.
    return {"control_rate":float(a),"treatment_rate":float(b),"difference":float(delta),
            "low":float(delta-Z*se),"high":float(delta+Z*se),"p_value":float(math.erfc(abs(z)/math.sqrt(2))),
            "n_per_arm":len(control)}

def required_n(p0,p1,power=.8):
    if not 0<p0<1 or not 0<p1<1 or p0==p1:raise ValueError("Require distinct probabilities in (0,1)")
    avg=(p0+p1)/2
    return math.ceil((Z*math.sqrt(2*avg*(1-avg))+NormalDist().inv_cdf(power)*math.sqrt(p0*(1-p0)+p1*(1-p1)))**2/(p1-p0)**2)

def power_curve(p0,p1):
    rng=np.random.default_rng(993);ns=[250,500,1000,2000,4000,8000]
    out=[]
    for n in ns:
        a=rng.binomial(n,p0,2000)/n;b=rng.binomial(n,p1,2000)/n
        pooled=(a+b)/2;z=np.abs(b-a)/np.sqrt(np.maximum(1e-12,pooled*(1-pooled)*2/n))
        a0=rng.binomial(n,p0,2000)/n;b0=rng.binomial(n,p0,2000)/n;pool=(a0+b0)/2
        z0=np.abs(b0-a0)/np.sqrt(np.maximum(1e-12,pool*(1-pool)*2/n))
        out.append({"n_per_arm":n,"power":float(np.mean(z>Z)),"null_rejection":float(np.mean(z0>Z))})
    return out

def ab_experiment(p,pi):
    p0=float(p[:,0].mean());p1=float(np.sum(p*pi,1).mean());n=4000
    rng=np.random.default_rng(991)
    # Independent randomized arms from the same context population in the simulator.
    c=rng.random(n)<p[rng.integers(len(p),size=n),0]
    u=rng.integers(len(p),size=n);a=(rng.random(n)<pi[u,1]).astype(int)
    t=rng.random(n)<p[u,a]
    return {"truth_control":p0,"truth_treatment":p1,"truth_difference":p1-p0,
            "experiment":ab_result(c,t),"required_n_80":required_n(p0,p1),
            "required_n_90":required_n(p0,p1,.9),"power_curve":power_curve(p0,p1),
            "replications_per_power_point":2000,"alpha":.05}

def monitoring(x,p0,p1,pi,shares,threshold):
    rng=np.random.default_rng(555);rows=[];reference_low=None
    for t in range(8):
        drift=t>=4
        mu=logging_policy(x,threshold,"Weak overlap" if t>=6 else "Healthy overlap")
        distribution=np.where(x[:,0,1]<=threshold,2.0,1.) if drift else np.ones(len(x))
        distribution=distribution/distribution.sum()
        u,a,r=log_sample(rng,x,p1 if drift else p0,mu,N,distribution)
        est,diag=estimates(x[u],a,r,pi[u],mu[u])
        low=float(np.mean(x[u,0,1]<=threshold))
        if reference_low is None:reference_low=low
        exposure=shares[u,a].mean(0)
        row={"window":t+1,"logged_reward":float(r.mean()),"target_dr":est["Doubly robust"],"ess_fraction":diag["ess"]/N,
             "max_weight":diag["max_weight"],"low_head_share":low,"context_shift":abs(low-reference_low),
             "tail_slots":float(exposure[0]),"cold_slots":float(exposure[3]),"alerts":[]}
        if row["ess_fraction"]<.20:row["alerts"].append("Low overlap ESS")
        if row["context_shift"]>.10:row["alerts"].append("Context drift")
        if row["cold_slots"]<.10-1e-9:row["alerts"].append("Cold exposure floor")
        if rows and row["logged_reward"]<rows[0]["logged_reward"]-.05:row["alerts"].append("Logged reward drop")
        rows.append(row)
    return rows

def benchmark(rows,sha,metadata,p4):
    if sha!=p4["sha256"]:raise ValueError("Dataset mismatch")
    train,_,cut=split(rows)
    x,shares=contexts(Features(train,metadata),np.array(p4["weights"]))
    threshold=float(np.median(x[:,0,1]))
    p0=probabilities(x)[:,[0,2]];p1=probabilities(x,True)[:,[0,2]]
    x=x[:,[0,2]];shares=shares[:,[0,2]]
    pi=policy(x,threshold)
    comparisons={name:evaluate(x,p1,pi,logging_policy(x,threshold,name)) for name in ("Healthy overlap","Weak overlap","No support")}
    return {"dataset":"MovieLens 100K pre-cutoff features; all rewards and action logs synthetic","sha256":sha,"cutoff":cut,
            "simulated":True,"context_users":len(x),"log_size":N,"seeds":list(SEEDS),"head_threshold":threshold,
            "actions":["Reference","Tail discovery"],"scenarios":comparisons,"ab":ab_experiment(p1,pi),
            "monitoring":monitoring(x,p0,p1,pi,shares,threshold)}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ml-100k.zip");p.add_argument("--phase4",default="docs/phase4.json");p.add_argument("--output",default="docs/phase7.json");a=p.parse_args()
    rows,sha=load(a.data);d=benchmark(rows,sha,genres(a.data),json.loads(Path(a.phase4).read_text()))
    Path(a.output).write_text(json.dumps(d,indent=2)+"\n")
    for name,r in d["scenarios"].items():
        print(name,r,flush=True)
    print("AB:",d["ab"],flush=True)
if __name__=="__main__":main()
