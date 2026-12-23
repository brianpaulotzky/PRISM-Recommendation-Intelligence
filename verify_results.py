"""Check a committed benchmark against a freshly executed benchmark."""
import json
import math
import sys

def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): check(x,y)
    elif isinstance(a,float): assert math.isclose(a,b,abs_tol=1e-10)
    else: assert a==b, (a,b)

if __name__=="__main__":
    with open(sys.argv[1]) as f: a=json.load(f)
    with open(sys.argv[2]) as f: b=json.load(f)
    check(a,b)
    print("Committed benchmark matches fresh execution.")
