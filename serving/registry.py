"""Versioned, checksum-verified local snapshot registry (no pickle)."""
import hashlib,json
from pathlib import Path
import numpy as np

KS=(5,10,20)
REFERENCE="reference-v1"
FALLBACK="popularity-v1"
VERSIONS=(REFERENCE,FALLBACK)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_registry(path,arrays,metadata):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/"snapshot.npz",**arrays)
    manifest={"schema_version":1,"artifact":"snapshot.npz","sha256":sha256(path/"snapshot.npz"),
              "default":REFERENCE,"rollback":FALLBACK,"versions":{
                  REFERENCE:{"policy":"Phase 4 pairwise ranker / 10% cold quota","status":"offline reference"},
                  FALLBACK:{"policy":"Train-known popularity, seen items excluded","status":"rollback / cold user fallback"}},
              **metadata}
    (path/"registry.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest

class Registry:
    def __init__(self,path,active=None):
        path=Path(path);self.manifest=json.loads((path/"registry.json").read_text())
        if self.manifest["schema_version"]!=1 or self.manifest["artifact"]!="snapshot.npz":raise ValueError("Unsupported artifact schema")
        if sha256(path/"snapshot.npz")!=self.manifest["sha256"]:raise ValueError("Artifact checksum mismatch")
        self.active=active or self.manifest["default"]
        if self.active not in VERSIONS or set(self.manifest["versions"])!=set(VERSIONS):raise ValueError("Unregistered model version")
        with np.load(path/"snapshot.npz",allow_pickle=False) as z:
            self.user_ids=z["users"];self.item_ids=z["items"];self.cold=z["cold"]
            self.fallback=z["fallback"];self.lists={v:z[v] for v in VERSIONS}
        if self.cold.shape!=(len(self.item_ids),) or len(set(self.user_ids))!=len(self.user_ids) or len(set(self.item_ids))!=len(self.item_ids):
            raise ValueError("Malformed snapshot")
        self.users={int(u):j for j,u in enumerate(self.user_ids)}
        for v,arr in self.lists.items():
            if arr.shape!=(len(KS),len(self.users),max(KS)):raise ValueError("Malformed model list")
            for k,block in zip(KS,arr):
                if np.any(block[:,:k]<0) or np.any(block[:,:k]>=len(self.item_ids)):raise ValueError("Invalid item index")
                if any(len(set(row[:k]))!=k for row in block):raise ValueError("Duplicate recommendation")
        if len(self.fallback)<max(KS) or np.any(self.fallback<0) or np.any(self.fallback>=len(self.item_ids)) or np.any(self.cold[self.fallback]) or len(set(self.fallback))!=len(self.fallback):
            raise ValueError("Invalid fallback")
    def recommend(self,user_id,k):
        if k not in KS:raise ValueError("Unsupported K")
        j=self.users.get(user_id);known=j is not None
        model=self.active if known else FALLBACK
        indices=self.lists[model][KS.index(k),j,:k] if known else self.fallback[:k]
        return {"model_version":model,"known_user":known,"k":k,"recommendations":[
            {"item_id":int(self.item_ids[i]),"rank":r+1,"new_item":bool(self.cold[i])}
            for r,i in enumerate(indices)]}
