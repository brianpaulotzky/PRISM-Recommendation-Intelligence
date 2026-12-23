"""Compare deterministic Phase 3 outputs, excluding volatile latency measurements."""
import json,sys
from verify_results import check
def canonical(path):
    with open(path) as f:d=json.load(f)
    d.pop("latency_environment")
    for c in d["cohorts"].values():c.pop("latency")
    return d
check(canonical(sys.argv[1]),canonical(sys.argv[2]))
print("Phase 3 deterministic outputs match (latencies excluded).")
