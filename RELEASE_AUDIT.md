# PRISM v1.0 release audit

Date: 2026-12-23. Local Python 3.12.16, NumPy 2.3.5; OpenBLAS threads=2. The official MovieLens ZIP was present locally and its SHA-256 matched the pinned archive. This is a reproducibility audit of a portfolio demonstration, not production certification.

Independent execution used fresh output paths and the repository's verification scripts. Source benchmark JSON files were not overwritten. Phase 10 derives its release index solely from the archived aggregates, checking original dataset fingerprints and cohort membership counts.

| Phase | Audit |
|---|---|
| 1 Baselines | Verified fresh summary against archive |
| 2 Factorization | Verified fresh summary against archive |
| 3 Neural retrieval | Verified fresh deterministic outputs; latency excluded |
| 4 Learning to rank | Verified fresh summary against archive |
| 5 Responsible personalization | Verified fresh summary against archive |
| 6 Bandits | Verified fresh synthetic feedback simulation against archive |
| 7 Off-policy / A/B | Verified fresh synthetic feedback simulation against archive |
| 8 Serving | Verified stable serving invariants; actual local latency varies |
| 9 MLOps | Verified fresh historical replay metrics, gates and rollback |
| 10 Release index | Verified fresh index against archive |
| Automated local tests | 44 passed; dashboard JavaScript syntax check passed |

## Independent serving rerun

The local load test issued 5,760 timed requests to the FastAPI service with 0 unexpected errors. Warmups and a separate deliberately invalid request stress exercise are excluded from timed counts.

| Concurrent clients | Requests | Throughput (requests/s) | Client p95 (ms) |
|---:|---:|---:|---:|
| 1 | 1,920 | 426.62 | 4.24 |
| 4 | 1,920 | 540.95 | 12.64 |
| 16 | 1,920 | 577.39 | 46.06 |

The injected 5% error and cold-user mix alerts fired as expected, with zero new-item quota violations. Timings differ from the Phase 8 archive due to host conditions; the verifier intentionally checks stable invariants rather than identical latency. No traffic is real customer traffic.

## Prior CI evidence

- [Phase 9 complete-data replay](https://github.com/brianpaulotzky/PRISM-Recommendation-Intelligence/actions/runs/51465058419): successful verified dataset download, retraining, metrics comparison, tests and report upload.
- [Phase 9 integration CI](https://github.com/brianpaulotzky/PRISM-Recommendation-Intelligence/actions/runs/51465058377): successful unit checks, JavaScript syntax, Docker build and integration fixture.
- The final release commit triggers standard integration CI. The manually dispatchable full benchmark workflow now covers all ten phases; hosted full-workflow execution is separate from this local audit.

## Reproduce

Run the steps in `.github/workflows/benchmark.yml` using the pinned MovieLens archive and fresh output paths. Phase 10 can be reproduced without the raw archive: `python phase10.py --output /tmp/phase10.json`, then `python verify_results.py docs/phase10.json /tmp/phase10.json`. The aggregate index records SHA-256 fingerprints for every source phase.

## Remaining limitations

MovieLens is explicit historical feedback, with selection bias and sparse cold-start coverage; chronological holdouts are reused by design. Catalog metadata availability is assumed. Scores are conditional on their cohorts. Phases 6–7 rewards and Phase 9 faults are synthetic, and the local serving benchmark is not a production SLA. A publicly hosted backend, authentication, real A/B traffic, signed deployment artifacts and production monitoring remain outside v1.0.
