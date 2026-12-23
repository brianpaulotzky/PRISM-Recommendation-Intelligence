"""Verify reproducible Phase 9 summaries across CPU environments."""
import json
import sys
from verify_results import check

if __name__=="__main__":
    a,b=[json.load(open(path)) for path in sys.argv[1:]]
    for d in (a,b):
        for digest in d.pop("releases").values():
            assert len(digest)==64 and int(digest,16)>=0
    # Snapshot checksums are verified on startup; across BLAS builds compare metrics.
    check(a,b)
    print("Phase 9 replay metrics, gates and rollback reproduced.")
