"""Compile actual MovieLens training-only recommendation lists, not raw ratings."""
import argparse,json
from pathlib import Path
import numpy as np
from prism import load,split,rank,metrics
from phase2 import genres
from phase4 import Features,queries,rerank
from serving.registry import KS,REFERENCE,FALLBACK,write_registry,sha256

def build(data,phase4,out):
    rows,sha=load(data);train,test,cut=split(rows)
    p=json.loads(Path(phase4).read_text())
    if p["sha256"]!=sha or p["selection"]["policy"]!="Quota 10% / MMR 0":raise ValueError("Unexpected reference provenance")
    f=Features(train,genres(data));c=f.c;w=np.array(p["weights"])
    shape=(len(KS),len(c.users),max(KS))
    lists={v:np.full(shape,-1,int) for v in (REFERENCE,FALLBACK)}
    cold=~c.known
    for j in range(len(c.users)):
        score=f.matrix(j)@w;seen=c.seen[j]
        for q,k in enumerate(KS):
            rec=rerank(score,seen,c.known,c.g,k,.1,0.)
            baseline=rank(c.pop,seen|cold,k)
            assert len(rec)==len(baseline)==k and not seen[rec].any() and not seen[baseline].any()
            assert cold[rec].sum()>=round(k*.1)
            lists[REFERENCE][q,j,:k]=rec;lists[FALLBACK][q,j,:k]=baseline
    fallback=rank(c.pop,cold,max(KS))
    historical={}
    for v,arr in lists.items():
        rr=[metrics(arr[KS.index(10),j,:10],rel,10)["ndcg"] for j,rel in queries(f,test)]
        historical[v]={"ndcg_at_10":float(np.mean(rr)),"evaluated_users":len(rr)}
    expected=p["test"]["models"][p["selection"]["policy"]]["10"]["all"]["ndcg"]
    if abs(historical[REFERENCE]["ndcg_at_10"]-expected)>1e-10:raise ValueError("Reference regression against Phase 4")
    return write_registry(out,{"users":c.users,"items":c.items,"cold":cold,"fallback":fallback,**lists},
                          {"dataset_sha256":sha,"phase4_sha256":sha256(phase4),"cutoff":cut,"training_users":len(c.users),
                           "catalog_items":len(c.items),"training_ratings":len(train),"historical_diagnostic":historical})
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ml-100k.zip");p.add_argument("--phase4",default="docs/phase4.json");p.add_argument("--out",default="artifacts");a=p.parse_args()
    print(json.dumps(build(a.data,a.phase4,a.out),indent=2))
if __name__=="__main__":main()
