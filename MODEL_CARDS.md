# PRISM v1.0 — model cards and governance

## Intended use

A reproducible research and portfolio demonstration for movie/content recommendation, candidate retrieval and responsible ranking. Intended users are engineers, analysts and reviewers evaluating offline trade-offs. **Not** a production service, causal business uplift estimate, demographic fairness certification or decision system for sensitive domains. A business must acquire rights to its own data and validate privacy, security and prospective outcomes before use. MovieLens data are not redistributed.

## Core model cards

| Model family | Inputs and method | Intended role | Known limitations |
|---|---|---|---|
| Popularity / item cosine CF | Pre-cutoff positive ratings; counts / shrunk co-occurrence | Baseline and cold-user fallback | Popularity bias, sparse histories |
| SVD-16 / ALS-16 | Implicit user–item matrix; latent factor models | Warm retrieval; selected on earlier validation | No native cold-item personalization; historical cohort |
| Genre content / hybrid | Catalog genre vectors, historical preferences / CF | Metadata-aware retrieval and comparison | Coarse genres; catalog metadata availability assumption |
| Two-tower / NCF | Training-only implicit interactions and item features | Neural retrieval / scoring; cold-item pathway for two-tower | Offline sampled negatives are not evidence of dislike; may not beat simpler models |
| Pairwise ranker / quota re-ranker | Popularity, CF, SVD, genre, recency, sequential signals, cold flag | Phase 4 reference uses 10% cold quota | Exposure and relevance trade-off; not pointwise calibrated |
| Tail-boost candidate | Reference ranking plus long-tail score boost | Offline exploration | Selected candidate failed held-out relevance guardrail; not promoted |
| Adaptive / counterfactual policies | Synthetic feedback, known logging propensities, frozen MovieLens-derived context | Research on bandits, IPS/SNIPS/DR, randomized experiments | Assumed response model; overlap and variance limitations; no real clicks or causal lift |
| Phase 9 retrained challenger | Additional 60–70% chronological training window | Passed retrospective quality gate at fixed 70% cutoff | Different snapshot from Phase 8; reused historical windows; no prospective promotion |

## Evaluation and decision policy

- Global chronological cutoff; positive ratings ≥4; exclude previously seen items. Report cohorts with user count, candidate catalog, targets and K. Warm-catalog and full-catalog metrics are not interchangeable.
- Warm SVD NDCG@10 0.172699 is a historical diagnostic, not a globally optimal recommender. Full-catalog Phase 4 reference NDCG@10 0.157394 with 10% new-item slots. Phase 8 serves this frozen reference by default; unknown users get training-known popularity.
- The Phase 9 local replay uses NDCG and recall floors of champion minus 0.005 absolute, at least 50 matched eligible users and ≥10% new-item exposure. These point-estimate gates are not statistical non-inferiority tests. Shadow replay does not send traffic to an actual production environment.
- Operational thresholds: 1% error rate, 50 ms server p95 and PSI 0.20 (illustrative). Actual measured latency is machine/workload dependent. Checksum-verified local registry validates snapshot schema, list uniqueness and item ranges. Local rollback requires process restart; never expose a privileged mutation endpoint.

## Risks and control ownership

| Risk | Implemented control | Before real deployment |
|---|---|---|
| Temporal leakage / test reuse | Chronological splits; validation-selected policies; report retrospective reuse | New prospective holdout, availability-aware features |
| Catalog concentration | Coverage, genre diversity, tier exposure and guardrail reporting | Agree on product-level exposure constraints and monitor subgroups |
| Cold-start and coverage bias | Cohort-specific metrics, unknown-user fallback, new-item quota | Validate onboarding and catalog changes |
| Causal overclaim | Simulation labels, IPS/SNIPS/DR support diagnostics, A/B power | Consent-aware randomized exposure and validated logging |
| Data privacy & licensing | No raw ratings or user-specific artifacts committed; public aggregates only | Rights review, deletion/retention and access-control policy |
| Supply chain / security | Pinned dataset hash, verified local snapshots, non-root Docker | Signed artifacts, SBOM, authentication, authorization, rate limits |
| Operational failure | Local fault injection, alerts and rollback | Persistent telemetry, on-call, staged rollout, external load test and SLA |
| Ongoing monitoring | Drift, ranking, exposure and health thresholds | Named human owner, alert triage and approvals with incident playbook |

## Operational review checklist (proposed, not a live program)

1. Data owner confirms lawful access, dataset version, retention and expected schema.
2. ML owner reviews cohort quality, uncertainty, coverage and the candidate selection policy.
3. Platform owner validates signed image/model, service health and restart/rollback.
4. Product owner approves prospective experimental metrics and stopping criteria.
5. Incident owner monitors health and drift; revert on breached gates and investigate before re-promotion.

Audit evidence: [aggregate release index](docs/phase10.json), [Phase 9 report](docs/phase9.json), [Phase 8 report](docs/phase8.json), and [reproducibility workflow](.github/workflows/benchmark.yml).
