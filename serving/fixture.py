"""Tiny synthetic CI fixture. Never used for the measured MovieLens workload."""
import argparse
import numpy as np
from serving.registry import KS,REFERENCE,FALLBACK,write_registry
def fixture(path):
    users=np.array([1,2]);items=np.arange(1,41);cold=np.arange(40)>=35
    arr=np.full((3,2,20),-1,int);ref=arr.copy()
    for q,k in enumerate(KS):
        for j in range(2):
            arr[q,j,:k]=np.arange(j,j+k)
            n=round(k*.1);ref[q,j,:k]=np.r_[np.arange(j,j+k-n),np.arange(35,35+n)]
    return write_registry(path,{"users":users,"items":items,"cold":cold,"fallback":np.arange(20),REFERENCE:ref,FALLBACK:arr},
                          {"dataset":"synthetic test fixture","training_users":2,"catalog_items":40})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path");fixture(p.parse_args().path)
