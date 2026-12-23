"""Retrospective MLOps replay; never deploys to a production service."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from prism import load, metrics, rank
from phase2 import genres
from phase4 import Features, pair_data, fit_pairwise, queries, rerank
from serving.registry import KS, REFERENCE, FALLBACK, Registry, write_registry, sha256

BINS = np.array([-1, 0, 5, 20, 100, 500, np.inf])
THRESHOLDS = {"psi": .20, "ndcg_delta": -.005, "recall_delta": -.005,
              "min_users": 50, "min_cold_share": .10, "error_rate": .01, "p95_ms": 50.}

def psi(reference, current, bins):
    if not len(reference) or not len(current):
        raise ValueError("Empty drift window")
    a = np.histogram(reference, bins)[0] + .5
    b = np.histogram(current, bins)[0] + .5
    p, q = a/a.sum(), b/b.sum()
    return float(np.sum((q-p)*np.log(q/p)))

def drift(train, reference, current):
    # Fix activity counts at the first cutoff for both windows.
    def counts(col):
        ids, n = np.unique(train[:,col], return_counts=True)
        lookup = dict(zip(ids,n))
        return [[lookup.get(x,0) for x in rows[:,col]] for rows in (reference,current)]
    out = {}
    for name,col in (("user_history",0),("item_history",1)):
        a,b = counts(col)
        out[name] = psi(a,b,BINS)
    out["rating"] = psi(reference[:,2],current[:,2],[.5,1.5,2.5,3.5,4.5,5.5])
    return out

def evaluate(f, holdout, weights):
    c=f.c; rows=[]; lists=[]
    for j, rel in queries(f,holdout):
        rec=rerank(f.matrix(j)@weights,c.seen[j],c.known,c.g,10,.1,0.)
        rows.append({**metrics(rec,rel,10),"cold_share":float((~c.known[rec]).mean())})
        lists.append(rec)
    if not rows: raise ValueError("No eligible users")
    return {"users":len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ("ndcg","recall","cold_share")}},lists

def gate(champion, challenger):
    checks={"minimum_users": challenger["users"]>=THRESHOLDS["min_users"] and champion["users"]==challenger["users"],
            "ndcg": challenger["ndcg"]-champion["ndcg"]>=THRESHOLDS["ndcg_delta"],
            "recall": challenger["recall"]-champion["recall"]>=THRESHOLDS["recall_delta"],
            "cold_exposure": challenger["cold_share"]>=THRESHOLDS["min_cold_share"]-1e-10}
    return {k:bool(v) for k,v in checks.items()}

def healthy(error_rate,p95_ms):
    return bool(np.isfinite(error_rate) and np.isfinite(p95_ms) and 0<=error_rate<=THRESHOLDS["error_rate"] and 0<=p95_ms<=THRESHOLDS["p95_ms"])

def write_pointer(root, release):
    # Validate the immutable release before atomically switching the local pointer.
    if release not in ("champion","challenger","control"):
        raise ValueError("Invalid release")
    root=Path(root); Registry(root/release)
    with tempfile.NamedTemporaryFile(mode="w",dir=root,delete=False) as f:
        json.dump({"release":release,"sha256":sha256(root/release/"registry.json")},f)
        f.flush();os.fsync(f.fileno());name=f.name
    os.replace(name,root/"active.json")

def active_path(root):
    root=Path(root);p=json.loads((root/"active.json").read_text())
    if p["release"] not in ("champion","challenger","control"):raise ValueError("Invalid release")
    dest=root/p["release"]
    if sha256(dest/"registry.json")!=p["sha256"]:raise ValueError("Manifest checksum mismatch")
    return dest

def release(root,name,f,w,metadata):
    c=f.c; shape=(len(KS),len(c.users),max(KS))
    arrays={v:np.full(shape,-1,int) for v in (REFERENCE,FALLBACK)}
    for j in range(len(c.users)):
        scores=f.matrix(j)@w
        for q,k in enumerate(KS):
            a=rerank(scores,c.seen[j],c.known,c.g,k,.1,0.)
            b=rank(c.pop,c.seen[j]|~c.known,k)
            if len(a)!=k or len(b)!=k or c.seen[j,a].any() or c.seen[j,b].any() or (~c.known[a]).sum()<round(k*.1):
                raise ValueError("Invalid release list")
            arrays[REFERENCE][q,j,:k]=a;arrays[FALLBACK][q,j,:k]=b
    return write_registry(Path(root)/name,{"users":c.users,"items":c.items,"cold":~c.known,
             "fallback":rank(c.pop,~c.known,max(KS)),**arrays},{**metadata,"release":name})

def replay(data,root,phase4):
    rows,sha=load(data);meta=genres(data);p=json.loads(Path(phase4).read_text())
    if p["sha256"]!=sha:raise ValueError("Reference provenance mismatch")
    cuts={x:int(np.sort(rows[:,3])[int(len(rows)*x)]) for x in (.4,.5,.6,.7,.8)}
    def before(x):return rows[rows[:,3]<cuts[x]]
    def window(a,b):return rows[(rows[:,3]>=cuts[a])&(rows[:,3]<cuts[b])]
    # Refit the original training pairs plus one new chronological window.
    diffs=[pair_data(Features(before(a),meta),window(a,b)) for a,b in ((.4,.5),(.5,.6),(.6,.7))]
    old=np.array(p["weights"]);new=fit_pairwise(np.vstack(diffs))
    if not np.allclose(old,fit_pairwise(np.vstack(diffs[:2])),atol=1e-10,rtol=0):raise ValueError("Reference training regression")
    f=Features(before(.7),meta)
    a,ar=evaluate(f,window(.7,.8),old);b,br=evaluate(f,window(.7,.8),new)
    checks=gate(a,b);passed=all(checks.values())
    shifts=drift(before(.6),window(.6,.7),window(.7,.8))
    overlap=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(ar,br)]))
    # Isolated replay releases: same cutoff, catalog and quota. No production mutation.
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError("Use a new empty release directory")
    common={"dataset_sha256":sha,"cutoff":cuts[.7],"training_users":len(f.c.users),"catalog_items":len(f.c.items),"training_ratings":len(before(.7))}
    m1=release(root,"champion",f,old,common)
    m2=release(root,"challenger",f,new,common)
    # Shadow scores are measured on real historical targets, without affecting the champion pointer.
    write_pointer(root,"champion")
    shadow_unchanged=active_path(root).name=="champion"
    if passed:write_pointer(root,"challenger")
    decision=active_path(root).name
    # Exercise the actual approved release, or an identical champion control if blocked.
    import shutil
    if not passed:shutil.copytree(root/"champion",root/"control")
    write_pointer(root,"champion")
    from fastapi.testclient import TestClient
    from serving.api import create_app
    uid=[int(u) for u in f.c.users[:10]]
    def probe():
        with TestClient(create_app(str(active_path(root)))) as client:
            assert client.get("/health").status_code==200
            out=[]
            for u in uid:
                response=client.get(f"/v1/recommend/{u}")
                response.raise_for_status();out.append(response.json())
            return out
    original=probe()
    deployed="challenger" if passed else "control"
    write_pointer(root,deployed)
    assert active_path(root).name==deployed
    probe()
    synthetic={"error_rate":.05,"p95_ms":80.}
    if not healthy(**synthetic):write_pointer(root,"champion")
    restored=probe()
    rollback=active_path(root).name=="champion" and original==restored
    if not rollback:raise RuntimeError("Rollback verification failed")
    # Restore the independent quality-only replay decision after the fault experiment.
    write_pointer(root,decision)
    # Later historic diagnostic, intentionally not used to promote; same frozen snapshot.
    later_a,_=evaluate(f,rows[rows[:,3]>=cuts[.8]],old)
    later_b,_=evaluate(f,rows[rows[:,3]>=cuts[.8]],new)
    return {"dataset":"MovieLens 100K","sha256":sha,"scope":"retrospective offline replay; synthetic operational fault; no real traffic",
            "cutoffs":{str(k):v for k,v in cuts.items()},"training_pairs":{"champion":sum(map(len,diffs[:2])),"challenger":sum(map(len,diffs))},
            "thresholds":THRESHOLDS,"drift":shifts,"drift_alerts":[k for k,v in shifts.items() if v>=THRESHOLDS["psi"]],
            "synthetic_rating_shift_psi":psi(window(.6,.7)[:,2],np.ones(len(window(.7,.8))),[.5,1.5,2.5,3.5,4.5,5.5]),
            "validation":{"champion":a,"challenger":b},"later_diagnostic":{"champion":later_a,"challenger":later_b},
            "gate":checks,"decision":decision,"shadow":{"queries":len(ar),"mean_top10_overlap":overlap,"champion_unchanged":shadow_unchanged},
            "releases":{"champion":m1["sha256"],"challenger":m2["sha256"]},
            "rollback":{"injected":synthetic,"deployed_release":deployed,"restored":rollback,"api_responses_identical":original==restored,"verified_requests":len(uid)},
            "active_release":active_path(root).name}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ml-100k.zip");p.add_argument("--phase4",default="docs/phase4.json")
    p.add_argument("--artifacts",default="artifacts/mlops");p.add_argument("--output",default="docs/phase9.json");a=p.parse_args()
    result=replay(a.data,a.artifacts,a.phase4);Path(a.output).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
