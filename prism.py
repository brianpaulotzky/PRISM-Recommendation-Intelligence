"""PRISM Phase 1: time-causal implicit recommendation evaluation."""
import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
KS = (5, 10, 20)
EXPECTED_SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"

def load(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as response:
            path.write_bytes(response.read())
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != EXPECTED_SHA256:
        raise ValueError("MovieLens archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows = np.loadtxt(io.BytesIO(z.read("ml-100k/u.data")), dtype=np.int64)
    if rows.shape != (100000, 4) or len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError("Unexpected MovieLens 100K data")
    return rows, checksum

def split(rows):
    cutoff = int(np.sort(rows[:, 3])[int(len(rows) * .8)])
    return rows[rows[:, 3] < cutoff], rows[rows[:, 3] >= cutoff], cutoff

def rank(scores, seen, k):
    candidates = np.flatnonzero(~seen)
    return candidates[np.lexsort((candidates, -scores[candidates]))[:k]]

def metrics(recs, relevant, k):
    hits = np.isin(recs[:k], list(relevant))
    discounts = 1 / np.log2(np.arange(2, len(hits) + 2))
    ideal = sum(1 / np.log2(np.arange(2, min(k, len(relevant)) + 2)))
    hit_idx = np.flatnonzero(hits)
    return dict(precision=float(hits.sum()/k), recall=float(hits.sum()/len(relevant)),
                ndcg=float(hits @ discounts / ideal), mrr=float(1/(hit_idx[0]+1)) if len(hit_idx) else 0.,
                hit_rate=float(hits.any()), map=float((np.cumsum(hits)*hits / np.arange(1,len(hits)+1)).sum()/min(k,len(relevant))))

def benchmark(rows, checksum):
    train, test, cutoff = split(rows)
    users, items = np.unique(train[:,0]), np.unique(train[:,1])
    ui, ii = {int(x):i for i,x in enumerate(users)}, {int(x):i for i,x in enumerate(items)}
    seen = np.zeros((len(users),len(items)), dtype=bool)
    positive = np.zeros(seen.shape, dtype=np.float64)
    for u,i,r,_ in train:
        seen[ui[u],ii[i]] = True
        if r >= 4: positive[ui[u],ii[i]] = 1
    popularity = positive.sum(axis=0)
    norms = np.sqrt(popularity)
    denom = norms[:,None]*norms[None,:]
    cooc = positive.T @ positive
    similarity = np.divide(cooc, denom, out=np.zeros_like(cooc), where=denom>0)
    # Shrink low-support coincidences; diagonal isn't a recommendation.
    similarity *= cooc / (cooc + 10)
    np.fill_diagonal(similarity,0)
    targets = {}
    excluded_users, excluded_items = 0, 0
    for u,i,r,_ in test:
        if r < 4: continue
        if u not in ui: excluded_users += 1; continue
        if i not in ii: excluded_items += 1; continue
        a,b = ui[u],ii[i]
        if not seen[a,b]: targets.setdefault(a,set()).add(b)
    totals = {m:{str(k):[] for k in KS} for m in ("Popularity","Item cosine CF")}
    coverage = {m:{str(k):set() for k in KS} for m in totals}
    for u,relevant in targets.items():
        cf = positive[u] @ similarity
        # Small popularity tie-break; full popularity fallback for empty positive history.
        cf = cf + 1e-9 * popularity/max(1,popularity.max())
        for m,scores in (("Popularity",popularity),("Item cosine CF",cf)):
            recs = rank(scores,seen[u],max(KS))
            for k in KS:
                totals[m][str(k)].append(metrics(recs,relevant,k))
                coverage[m][str(k)].update(recs[:k].tolist())
    result = {}
    for m,byk in totals.items():
        result[m] = {}
        for k,records in byk.items():
            result[m][k] = {key:float(np.mean([r[key] for r in records])) for key in records[0]}
            result[m][k]["coverage"] = len(coverage[m][k])/len(items)
    # Reproducible sample of original held-out ratings (not model-level averages).
    rng=np.random.default_rng(42)
    warm = [row for row in test if row[0] in ui and row[1] in ii]
    sample = []
    user_count=seen.sum(axis=1); item_count=seen.sum(axis=0)
    for j in rng.choice(len(warm),size=min(350,len(warm)),replace=False):
        u,i,r,t = warm[j]
        sample.append(dict(user_history=int(user_count[ui[u]]),item_popularity=int(item_count[ii[i]])))
    return dict(dataset="MovieLens 100K",source=URL,sha256=checksum,rows=len(rows),
        train_rows=len(train),test_rows=len(test),cutoff=cutoff,train_users=len(users),train_items=len(items),
        evaluated_users=len(targets),eligible_positives=sum(map(len,targets.values())),
        test_positives=int((test[:,2]>=4).sum()),excluded_cold_user_positives=excluded_users,
        excluded_cold_item_positives=excluded_items,models=result,sample=sample)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/ml-100k.zip")
    p.add_argument("--output",default="docs/results.json")
    a=p.parse_args()
    rows,checksum=load(a.data)
    result=benchmark(rows,checksum)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="sample"},indent=2))

if __name__=="__main__": main()
