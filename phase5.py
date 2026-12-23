"""Responsible personalization: catalog exposure, behavioral segments and uncertainty."""
import argparse,json
from pathlib import Path
import numpy as np
from prism import load,split,rank,metrics
from phase2 import genres,list_quality
from phase4 import Features,queries,rerank,scale

K=10
BOOSTS=(0.,.05,.1,.2,.3,.5)
SAMPLES=2000

def tiers(known,pop):
    """Bottom 50% / next 30% / top 20% of train-known catalog by positive counts."""
    out=np.full(len(known),3,int)
    items=np.flatnonzero(known);order=items[np.lexsort((items,pop[items]))]
    a=int(len(order)*.5);b=int(len(order)*.8)
    out[order[:a]]=0;out[order[a:b]]=1;out[order[b:]]=2
    return out

TIERS=("Long tail","Mid catalog","Head","New item")

def gini(counts):
    a=np.sort(np.asarray(counts,float));n=len(a)
    if not a.sum():return 0.
    return float(np.sum((2*np.arange(1,n+1)-n-1)*a)/(n*a.sum()))

def interval(a,seed=42):
    """User-level nonparametric percentile bootstrap; conditional on fitted model."""
    a=np.asarray(a,float)
    if not len(a):return None
    rng=np.random.default_rng(seed);b=a[rng.integers(0,len(a),size=(SAMPLES,len(a)))].mean(1)
    return {"mean":float(a.mean()),"low":float(np.quantile(b,.025)),"high":float(np.quantile(b,.975)),"n":len(a)}

def partition(v):
    a,b=np.quantile(v,[1/3,2/3])
    # Thresholds depend only on all training-known users, not held-out labels.
    return np.where(v<=a,0,np.where(v<=b,1,2)),[float(a),float(b)]

def config_name(b):return f"Tail boost {b:g}"

def audit(feat,holdout,w,quota,mmr,boosts):
    c=feat.c;tier=tiers(c.known,c.pop)
    activity=c.seen.sum(1)
    activity_group,activity_edges=partition(activity)
    head_pref=(c.p[:,tier==2].sum(1)/np.maximum(1,c.p.sum(1)))
    affinity_group,affinity_edges=partition(head_pref)
    records={};counts={};discounts={};targets=np.zeros(4,int);eval_count=0
    for j,rel in queries(feat,holdout):
        x=feat.matrix(j);score=x@w;mask=c.seen[j]
        rel_cold={i for i in rel if tier[i]==3}
        targets+=np.bincount(tier[list(rel)],minlength=4);eval_count+=1
        candidates={"Popularity":rank(x[:,0],mask,K),"Pairwise ranker":rank(score,mask,K)}
        for b in boosts:
            modified=scale(score,mask)+b*(tier==0)
            candidates[config_name(b)]=rerank(modified,mask,c.known,c.g,K,quota,mmr)
        for name,rec in candidates.items():
            m=metrics(rec,rel,K);q=list_quality(rec,c.g,c.pop);t=tier[rec]
            discounts.setdefault(name,np.zeros(4));counts.setdefault(name,np.zeros(len(tier),int))
            discounts[name]+=np.bincount(t,weights=1/np.log2(np.arange(2,len(t)+2)),minlength=4)
            np.add.at(counts[name],rec,1)
            records.setdefault(name,[]).append({"ndcg":m["ndcg"],"recall":m["recall"],
                "tail_share":float((t==0).mean()),"cold_share":float((t==3).mean()),
                "cold_recall":metrics(rec,rel_cold,K)["recall"] if rel_cold else None,
                "genre_diversity":q["genre_diversity"],"novelty_bits":q["novelty_bits"],
                "activity":int(activity_group[j]),"affinity":int(affinity_group[j])})
    models={}
    for name,r in records.items():
        cnt=counts[name];discount=discounts[name];n=int(cnt.sum())
        overall={key:interval([x[key] for x in r if x[key] is not None]) for key in ("ndcg","recall","tail_share","cold_share","cold_recall","genre_diversity","novelty_bits")}
        groups={}
        for dimension in ("activity","affinity"):
            group={}
            for i,label in enumerate(("Low","Medium","High")):
                sub=[x for x in r if x[dimension]==i]
                group[label]={"users":len(sub),"ndcg":interval([x["ndcg"] for x in sub]),"recall":interval([x["recall"] for x in sub]),"tail_share":interval([x["tail_share"] for x in sub])}
            groups[dimension]=group
        exposure={}
        for i,label in enumerate(TIERS):
            catalog=float((tier==i).mean())
            share=float(cnt[tier==i].sum()/n)
            discounted=float(discount[i]/discount.sum())
            exposure[label]={"catalog_share":catalog,"slot_share":share,"discounted_share":discounted,"share_ratio":discounted/catalog if catalog else None,"target_share":float(targets[i]/targets.sum()),"coverage":float((cnt[tier==i]>0).sum()/max(1,(tier==i).sum()))}
        models[name]={"overall":overall,"groups":groups,"exposure":exposure,"gini":gini(cnt),"catalog_coverage":float((cnt>0).mean())}
    return {"users":eval_count,"positives":int(targets.sum()),"cold_positives":int(targets[3]),"thresholds":{"activity":activity_edges,"head_affinity":affinity_edges},"models":models},records

def choose(validation):
    stats={}
    for b in BOOSTS:
        name=config_name(b)
        stats[name]={key:float(np.mean([x["models"][name]["overall"][key]["mean"] for x in validation])) for key in ("ndcg","tail_share","cold_recall")}
    base=stats[config_name(0.)]
    floor=.95*base["ndcg"];cold_floor=.9*base["cold_recall"]
    winner=max((n for n,v in stats.items() if v["ndcg"]>=floor and v["cold_recall"]>=cold_floor),key=lambda n:(stats[n]["tail_share"],stats[n]["ndcg"]))
    return winner,stats,floor,cold_floor

def paired(a,b):
    out={}
    for key in ("ndcg","recall","tail_share","cold_recall","genre_diversity"):
        out[key]=interval([x[key]-y[key] for x,y in zip(a,b) if x[key] is not None and y[key] is not None])
    return out

def benchmark(rows,sha,metadata,phase4):
    if phase4["sha256"]!=sha:raise ValueError("Dataset mismatch")
    w=np.array(phase4["weights"]);choice=phase4["selection"]["policy"]
    if choice=="Pairwise ranker":quota,mmr=0.,0.
    else:
        words=choice.split();quota=float(words[1].rstrip("%"))/100;mmr=float(words[-1])
    cuts={float(k):v for k,v in phase4["cutoffs"].items()}
    validation=[]
    for start,end in ((.6,.7),(.7,.8)):
        f=Features(rows[rows[:,3]<cuts[start]],metadata);hold=rows[(rows[:,3]>=cuts[start])&(rows[:,3]<cuts[end])]
        result,_=audit(f,hold,w,quota,mmr,BOOSTS);validation.append(result)
    winner,stats,floor,cold_floor=choose(validation)
    train,test,cut=split(rows);final,records=audit(Features(train,metadata),test,w,quota,mmr,BOOSTS)
    delta=paired(records[winner],records[config_name(0.)])
    return {"dataset":"MovieLens 100K","sha256":sha,"cutoffs":phase4["cutoffs"],"k":K,"bootstrap_replicates":SAMPLES,
        "base_policy":choice,"selection":{"policy":winner,"ndcg_floor":floor,"cold_recall_floor":cold_floor,"statistics":stats},
        "validation":[{"start":cuts[a],"end":cuts[b],"users":v["users"],"cold_positives":v["cold_positives"],"metrics":{n:{k:m["overall"][k]["mean"] for k in ("ndcg","tail_share","cold_recall")} for n,m in v["models"].items()}} for (a,b),v in zip(((.6,.7),(.7,.8)),validation)],
        "test":final,"paired_vs_phase4":delta}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ml-100k.zip");p.add_argument("--phase4",default="docs/phase4.json");p.add_argument("--output",default="docs/phase5.json");a=p.parse_args()
    rows,sha=load(a.data);phase4=json.loads(Path(a.phase4).read_text());d=benchmark(rows,sha,genres(a.data),phase4);Path(a.output).write_text(json.dumps(d,indent=2)+"\n")
    print("Selected",d["selection"]["policy"],d["selection"]["statistics"][d["selection"]["policy"]])
    for n,m in d["test"]["models"].items():print(n,{k:round(v["mean"],5) for k,v in m["overall"].items()},"gini",round(m["gini"],5),"coverage",round(m["catalog_coverage"],5))
    print("Paired CIs",d["paired_vs_phase4"])
if __name__=="__main__":main()
