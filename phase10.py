"""Derive a portfolio release index from committed aggregate evidence only."""
import argparse
import hashlib
import json
from pathlib import Path

def build(root):
    root=Path(root)
    files=["results.json"]+[f"phase{i}.json" for i in range(2,10)]
    raw={f:(root/f).read_bytes() for f in files}
    a={f:json.loads(v) for f,v in raw.items()}
    p1,p2,p3,p4,p5,p6,p7,p8,p9=[a[f] for f in files]
    sha=p1["sha256"]
    if any(p["sha256"]!=sha for p in (p2,p3,p4,p5,p6,p7,p9)) or p8["artifact"]["dataset_sha256"]!=sha:
        raise ValueError("Dataset provenance mismatch")
    if not (p2["test_cutoff"]==p3["test_cutoff"]==p1["cutoff"]==p4["cutoffs"]["0.8"]):
        raise ValueError("Test cutoff mismatch")
    w2=p2["cohorts"]["warm"];w3=p3["cohorts"]["warm"]
    assert w2["users"]==w3["users"]==p1["evaluated_users"]
    assert w2["positives"]==w3["positives"]==p1["eligible_positives"]
    assert w3["candidate_catalog"]==p1["train_items"]
    def row(name,phase,m,role="Historical diagnostic"):
        return {"model":name,"phase":phase,"ndcg":m["ndcg"],"recall":m["recall"],"coverage":m["coverage"],"role":role}
    warm=[row(n,2,m["10"],"Baseline" if n=="Popularity" else "Offline candidate") for n,m in w2["models"].items()]
    for n,m in w3["models"].items():
        if n=="Popularity":
            assert m["10"]["ndcg"]==w2["models"][n]["10"]["ndcg"]
            continue
        warm.append(row(n+" (Phase 3)" if n=="Genre content" else n,3,m["10"]))
    full=[]
    selected=p4["selection"]["policy"]
    for n,m in p4["test"]["models"].items():
        full.append(row(n,4,m["10"]["all"],"Phase 8 reference" if n==selected else "Historical diagnostic"))
    assert p5["test"]["users"]==p4["test"]["users"]["all"]
    assert p5["test"]["positives"]==p4["test"]["positives"]["all"]
    for n,m in p5["test"]["models"].items():
        if not n.startswith("Tail boost") or n=="Tail boost 0":continue
        v=m["overall"]
        full.append(row(n,5,{"ndcg":v["ndcg"]["mean"],"recall":v["recall"]["mean"],"coverage":m["catalog_coverage"]},
                        "Guardrail missed" if n==p5["selection"]["policy"] else "Historical diagnostic"))
    for rows in (warm,full):rows.sort(key=lambda r:(-r["ndcg"],r["model"]))
    return {"version":"1.0.0","dataset":p1["dataset"],"dataset_sha256":sha,"source_sha256":{f:hashlib.sha256(v).hexdigest() for f,v in raw.items()},
            "cohorts":{"warm":{"users":w2["users"],"positives":w2["positives"],"catalog":w3["candidate_catalog"],"models":warm},
                       "full":{"users":p4["test"]["users"]["all"],"positives":p4["test"]["positives"]["all"],"catalog":p4["test"]["catalog"],"models":full}},
            "evidence":{"ratings":p1["rows"],"observational":True,"simulated_feedback_phases":[6,7],
                        "http_timed_requests":sum(r["requests"] for r in p8["results"]),
                        "http_unexpected_errors":sum(r["errors"] for r in p8["results"]),
                        "mlops_gate_passed":sum(p9["gate"].values()),"mlops_gate_total":len(p9["gate"]),
                        "rollback_verified_requests":p9["rollback"]["verified_requests"],"production_deployed":False}}
def main():
    p=argparse.ArgumentParser();p.add_argument("--docs",default="docs");p.add_argument("--output",default="docs/phase10.json");args=p.parse_args()
    Path(args.output).write_text(json.dumps(build(args.docs),indent=2)+"\n")
if __name__=="__main__":main()
