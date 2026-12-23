"""Verify stable deployment benchmark invariants, not machine-dependent timing."""
import json,sys
from verify_results import check
a,b=(json.load(open(p)) for p in sys.argv[1:3])
for key in ("synthetic_workload","request_mix"):check(a[key],b[key])
for key in ("dataset_sha256","phase4_sha256","training_users","catalog_items","training_ratings","historical_diagnostic","versions","default","rollback"):
    check(a["artifact"][key],b["artifact"][key])
for x,y in zip(a["results"],b["results"]):
    for key in ("concurrency","requests","errors"):check(x[key],y[key])
    assert 0<y["p50_ms"]<=y["p95_ms"]<=y["p99_ms"] and y["throughput_rps"]>0
assert len(a["results"])==len(b["results"])
assert b["normal_monitor"]["total_errors"]==0 and b["normal_monitor"]["reference_quota_violations"]==0
assert b["stress_monitor"]["total_errors"]==5 and b["stress_monitor"]["reference_quota_violations"]==0
print("Serving benchmark stable invariants reproduced; performance is machine-dependent.")
