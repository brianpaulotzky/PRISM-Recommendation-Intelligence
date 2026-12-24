# PRISM — Personalized Recommendation Intelligence

PRISM is a reproducible offline recommendation benchmark for companies interested in improving content or product discovery. It measures ranking quality and catalog exposure before a business invests in more complex personalization. It does not claim a measured engagement, conversion or revenue lift.

## v1.0 — enterprise portfolio release

[Live interactive dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Model cards & governance](MODEL_CARDS.md) · [System architecture](ARCHITECTURE.md) · [Release index](docs/phase10.json) · [Release audit](RELEASE_AUDIT.md)

### What a company could do with PRISM

Compare content or product discovery strategies before spending on live experimentation, identify underexposed catalog items, evaluate cold-start behavior, and rehearse safe model rollouts. PRISM provides offline evidence and an engineering demonstration, not a measured revenue, conversion or retention gain.

### Executive evidence

| Evaluation scope | Measured result |
|---|---|
| Dataset | 100,000 MovieLens ratings; checksum-pinned |
| Warm catalog leaderboard | SVD-16: NDCG@10 **0.172699**, 95 users, 1,616 candidates |
| Full catalog diagnostic leaderboard | Quota 0% / MMR 0.15: NDCG@10 **0.169779**, 98 users, 1,682 candidates |
| Frozen serving reference | Quota 10% / MMR 0: NDCG@10 **0.157394**, 10% new-item slots |
| Local HTTP benchmark | 5,760 timed requests, zero unexpected errors (synthetic workload) |
| Local MLOps replay | 4/4 promotion gates; 10/10 restored API responses |

The two leaderboards have separate candidate sets and cohorts; they do not establish a global winner. The highest full-catalog historical score is a diagnostic, not the selected reference. Phase 10 derives 29 entries from existing measured artifacts (9 warm, 20 full); no new model performance is invented. Phase 6–7 reward metrics are **synthetic** and excluded from the ranking leaderboard. Phase 9 uses different historical windows and is shown separately. The dashboard retains the observation-level scatter sample, permanent dark theme and all earlier sections.

### Architecture

```mermaid
flowchart LR
 A[Verified data] --> B[Chronological evaluation]
 B --> C[Retrieval / ranking]
 C --> D[Quality / exposure gates]
 D --> E[Registry / local API]
 E --> F[Monitoring / replay]
 F --> G[Aggregate reports]
 G --> H[GitHub Pages]
```

See [full architecture](ARCHITECTURE.md) for actual/synthetic boundaries, and [model cards](MODEL_CARDS.md) for limitations, controls and proposed production review.

### Portfolio accomplishment examples

- Built a ten-phase recommendation intelligence platform on MovieLens 100K, benchmarking collaborative filtering, factorization, neural retrieval, learning-to-rank and exposure-aware re-ranking using chronological validation.
- Implemented checksum-verified FastAPI/Docker serving and monitored 5,760 timed local HTTP requests with zero unexpected errors under a synthetic workload.
- Developed reproducible champion–challenger replay, drift monitoring and rollback checks, improving retrospective recall@10 from 0.07859 to 0.08509 (+8.27%) while preserving 10% new-item exposure.
- Implemented synthetic contextual-bandit and counterfactual policy evaluation (IPS, SNIPS, doubly robust), clearly separating simulated feedback from observed ratings.

### Release commands

```bash
pip install -r requirements.txt
python phase10.py --output /tmp/phase10.json
python verify_results.py docs/phase10.json /tmp/phase10.json
python -m unittest discover -s tests -v
python -m http.server 8000 --directory docs
```

The release index fingerprints all nine source JSON files. Previous phase results remain archived unchanged. Full replay and checks are documented in [RELEASE_AUDIT.md](RELEASE_AUDIT.md).

## Phase 9: automated MLOps

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Measured replay report](docs/phase9.json) · [MLOps workflow](.github/workflows/mlops.yml)

A reproducible champion–challenger replay refits the Phase 4 pairwise ranker using one additional chronological training window (60–70%); training pairs increase from 12,895 to 18,288. Both snapshots use identical training-only features and catalog at the 70% cutoff and the existing 10% cold-item quota. The promotion gate uses the next 70–80% window; 80–100% is a subsequent diagnostic, not a gate. These are retrospective windows already available in earlier phases, not a fresh independent prospective experiment. No real traffic or causal lift is measured.

| Historical ranking metric | Champion | Challenger |
|---|---:|---:|
| Gate-window NDCG@10 (76 users) | 0.113384 | 0.114797 |
| Gate-window Recall@10 | 0.078586 | 0.085088 |
| Gate-window new-item slot share | 10% | 10% |
| Later NDCG@10 (87 users) | 0.165674 | 0.166629 |
| Later Recall@10 | 0.104803 | 0.108251 |

All four local quality gates pass: at least 50 matching users, NDCG and recall no more than 0.005 absolute below champion, and at least 10% new-item share. This is a deterministic point-estimate non-inferiority guardrail, not statistical proof. Shadow ranking compares both lists on 76 matched historical queries (97.5% mean top-10 overlap), without changing the champion release pointer during comparison.

Historical data drift compares the 60–70% and 70–80% rating windows using fixed pre-60% user/item activity counts; PSI uses fixed bins and 0.5 pseudocount smoothing. Measured PSI: user history **0.04574**, item history **0.00220**, rating **0.03125**; all below the exploratory 0.20 alert threshold. An explicitly synthetic all-one-star rating distribution produces PSI **9.49886**, demonstrating alert sensitivity. No actual drift alarm fired.

An isolated local release directory stores checksum-validated snapshots and an atomically switched active pointer. Simulated fault inputs (5% error rate, 80 ms P95) breach the 1%/50 ms operational thresholds. The challenger is rolled back to the champion in that exercise; ten actual local FastAPI integration responses match the pre-deployment champion exactly. The separate quality-only run ends with challenger selected. This does not modify the Phase 8 registry or a live service. Snapshot files remain local; GitHub archives only aggregate reports.

### Reproduce the release replay

```bash
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python phase9.py --artifacts artifacts/mlops-run --output /tmp/phase9.json
python verify_phase9.py docs/phase9.json /tmp/phase9.json
python -m unittest discover -s tests -v
# Start a local API from the validated replay decision (restart required after a pointer change).
PRISM_ARTIFACT_DIR="$(python -c 'from phase9 import active_path; print(active_path("artifacts/mlops-run"))')" uvicorn serving.api:app --host 127.0.0.1 --port 8000
```

Use a new empty release directory for each replay. The push-triggered and manually dispatchable MLOps workflow downloads the checksum-verified original MovieLens dataset (official GroupLens URL, with a byte-identical HTTPS GitHub mirror as fallback on transport failure; TLS verification and the pinned SHA-256 remain mandatory), refits the models, verifies metrics and gates against the archived report, runs tests and uploads aggregate results. The CI replay selects the portable Haswell OpenBLAS kernel and tolerates up to 1e-6 absolute coefficient variation in refitting the frozen reference; ranking metrics and gate decisions must still reproduce. No scheduled jobs or automatic live deployment are enabled. Production requires dedicated data ingestion, persistent monitoring, authenticated routing/restart orchestration, signed artifacts, and a prospective validation dataset; the local pointer is single-writer and does not hot-swap a running backend.

## Phase 8: production ML engineering

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Measured serving benchmark](docs/phase8.json)

A local FastAPI service serves versioned precomputed top-K recommendation lists (K=5,10,20) from the checksum-verified MovieLens training split. The snapshot contains 751 training-known users, 1,682 catalog items and ranks derived from 79,999 pre-cutoff ratings. Raw ratings and generated user-specific snapshot files are not committed or distributed by Pages. The Phase 4 frozen pairwise weights and validation-selected 10% minimum new-item quota (rounded to nearest integer, ties-to-even for each K) are used for the reference. Seen items are excluded; an unknown user receives train-known popularity. The earlier experimental policies are not promoted.

| Registry version | Historical NDCG@10 (98 users) | Intended use |
|---|---:|---|
| reference-v1 | 0.157394 | Offline reference; exact Phase 4 regression match |
| popularity-v1 | 0.153275 | Rollback and unknown-user fallback |

The offline builder rejects dataset or held-out reference regression mismatch. Registry startup verifies the artifact SHA-256, schema, version, item ranges, unique lists and fallback validity. The checksum detects corruption, not a malicious replacement of both manifest and artifact; sign artifacts and verify trusted provenance for production. Explicit version selection at restart provides rollback without a public mutation endpoint. Registry metadata includes source dataset hash, Phase 4 artifact hash and historic diagnostic measures.

### Serve locally

```bash
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python -m serving.build
uvicorn serving.api:app --host 127.0.0.1 --port 8000
```

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
curl 'http://127.0.0.1:8000/v1/recommend/1?k=10'
curl http://127.0.0.1:8000/v1/metrics
```

Interactive OpenAPI documentation: http://127.0.0.1:8000/docs. Invalid user IDs or unsupported K return 422; model version, known-user flag, rank, item ID and new-item flag are returned. Roll back by stopping the local process and restarting with `PRISM_MODEL_VERSION=popularity-v1 uvicorn serving.api:app --host 127.0.0.1 --port 8000`. The fallback is a separate deterministic ranking, not a newly trained system.

### Docker

```bash
docker build -t prism:8 .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/artifacts:ro" prism:8
```

Image runs as non-root and mounts the locally generated artifact read-only. No raw dataset is built into the image. CI includes a container integration smoke test using a tiny synthetic registry fixture, separate from the actual MovieLens artifact.

### Measured HTTP serving benchmark

Synthetic request traffic, **actual measured loopback HTTP timing** (single uvicorn worker, persistent HTTP clients, warmed cached list lookup; not simulated latencies or customer traffic). Seed 81 produces 640 requests per repeat with 10% unknown users and mixed K. Three repeats per client concurrency yield 1,920 timed requests at each level, 5,760 total. Timing includes HTTP round trip and JSON decoding; throughput includes thread scheduling, excludes prewarming. Client latencies aggregate all three repeats; throughput = total requests / total timed wall seconds. Environment: Python 3.12.16, NumPy 2.3.5, Linux x86-64, reported 9 logical CPUs (not dedicated resource allocation).

| Concurrent clients | Requests | Unexpected errors | Requests/sec | P50 ms | P95 ms | P99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,920 | 0 | 543.3 | 1.49 | 3.55 | 6.29 |
| 4 | 1,920 | 0 | 978.3 | 3.59 | 7.03 | 10.84 |
| 16 | 1,920 | 0 | 744.9 | 17.53 | 41.74 | 67.76 |

The best measured throughput was at four clients, while 16 clients increased queueing/tail latency. This benchmark measures cache serving, not retrieval or model inference on demand, distributed concurrency, database/network delay, cold startup, or a production SLA. Actual timing varies by machine and load. An independent second run reproduced the NPZ bytes and all 5,760 requests succeeded; throughput at 1/4/16 clients was 502.0/760.8/824.8 req/s respectively, with P95 3.69/9.42/30.20 ms. The first run’s throughput peak at four clients is not a universal optimum.

Reproduce: `python -m serving.loadtest --artifacts artifacts --output /tmp/phase8.json`. `python verify_phase8.py docs/phase8.json /tmp/phase8.json` verifies stable provenance and workload/recommendation invariants without claiming timing is deterministic.

### Monitoring and architecture

Normal load included 315 additional warmup requests (6,075 API recommendations in total, zero errors). The last 2,000 requests yielded 23.18 ms server-side P95, 9.2% cold-user share and zero reference quota violations. New-item slot share is 8.99% for the mixed K schedule because the quota rounds per slate (K=5 rounds to zero). In a fresh 100-request stress window, 5 intentionally invalid K requests returned 422; 30 of 95 successful requests were unknown users (31.58%). Both the >1% error-rate and >20% unknown-user-mix alerts triggered. No quota violations occurred. Thresholds are examples, not real service objectives.

```mermaid
flowchart LR
    A[Verified MovieLens archive] --> B[Chronological build and regression check]
    B --> C[Versioned NPZ and checksum manifest]
    C --> D[FastAPI startup verification]
    E[Demo request] --> D
    D --> F[Cached reference or popularity fallback]
    F --> G[Ranked JSON]
    D --> H[Bounded in-process metrics]
    I[Loopback load harness] --> D
    I --> J[Published benchmark JSON]
    J --> K[Static GitHub Pages dashboard]
```

This is a production-oriented local demonstration, not a hosted recommendation backend. Public GitHub Pages hosts only static diagnostics. The service has no authentication and is intended for loopback or a protected gateway. In-process monitoring is per worker and resets on restart, with no durable event logging or centralized telemetry. Real deployment would require authentication/authorization, privacy controls, rate limiting, signed model artifacts, scalable retrieval for unseen contexts, telemetry export, and the Phase 7 real-world experiment guardrails.

## Phase 7: counterfactual policy evaluation and experimentation

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Phase 7 artifact](docs/phase7.json)

**All action logs, propensities, binary rewards and A/B outcomes in this phase are synthetic.** MovieLens provides 751 training-known user contexts and the two Phase 6 validation-eligible frozen slates (reference and tail discovery). The previously defined Phase 6 drift response function supplies the synthetic oracle; no final ratings are used. The fixed target policy selects tail discovery with probability 0.75 for users at or below the median training head affinity and 0.25 otherwise. These probabilities are illustrative and not tuned. The healthy logging policy chooses tail with probability 0.35/0.20 in the respective groups; weak logging uses 0.03/0.01. A third regime never logs tail discovery, so the target value is **not identified**. Every impression samples a training context with replacement. The independent experimental unit is a simulated arrival, not a distinct real customer.

For 120 seeded replications of 4,000 impressions per supported regime (960,000 logged decisions total), estimate the fixed target value using the behavior propensity μ and target probability π. With w = π(a|x)/μ(a|x), IPS is mean(w*r); SNIPS is sum(w*r)/sum(w); doubly robust is mean(sum_a π(a|x)*q(x,a) + w*(r-q(x,a))). The direct model uses only the first term. Nuisance predictions q are action-specific ridge linear probability models (regularization 1, clipped to [0,1]) fitted on the opposite half of the logged data; prediction uses only observed rewards from the fit fold. The oracle is used only to calculate known target truth, bias, RMSE and coverage. Exact logging propensities are supplied by the simulator. No outcome is imputed as a true observed reward.

| Estimator | Healthy RMSE (pp) | Weak RMSE (pp) | Healthy CI coverage | Weak CI coverage |
|---|---:|---:|---:|---:|
| Direct model | 0.903 | 2.598 | 12.50% | 1.67% |
| IPS | 0.960 | 3.011 | 93.33% | 95.83% |
| SNIPS | 0.904 | **2.584** | 94.17% | 95.83% |
| Doubly robust | 0.905 | 2.677 | 94.17% | 95.83% |

Known synthetic target value: 26.447%. Healthy mean effective sample size (ESS = sum(w)^2/sum(w^2)) is 2,934.9 of 4,000 (73.37%); weak overlap reduces ESS to 311.5 (7.79%) and raises the maximum observed weight from 2.14 to 25. The healthy DR mean is 26.426%, bias −0.021 pp. Nominal 95% intervals use normal influence-score standard errors (SNIPS ratio delta method, DR cross-fitted score). The naive direct-model plug-in interval deliberately ignores nuisance-fitting uncertainty and has unacceptable coverage; do not use it for policy decisions. The observed Monte Carlo coverage is specific to these seeds and simulator, not a guarantee. Zero support is rejected explicitly; even DR cannot repair non-identification without additional assumptions.

### Randomized A/B and power (synthetic)

An independent equal-allocation simulation draws 4,000 arrivals per arm from the same training-context population; control serves the reference slate and treatment samples the fixed target. Under the hypothetical drift environment, the expected absolute effect is +5.46 pp. Observed control reward 20.225%, treatment 26.900%, difference +6.675 pp (unpooled normal 95% CI +4.821 to +8.529 pp; pooled two-sided z-test p=2.01e-12). At α=0.05, the approximate sample required per arm for the known hypothetical effect is 953 at 80% power and 1,275 at 90% power. A 2,000-replication binomial simulation at each sample size estimates power and null rejection; at 1,000 per arm, power is 83.4% and null rejection 4.55%. This is a design example, not a business forecast; a real experiment must specify its minimum detectable effect and randomization unit upfront, account for clustering/attrition and avoid repeated peeking.

### Monitoring and proposed production architecture

Eight 4,000-impression synthetic windows show preference/context mix drift starting at window 5 and weak overlap starting at window 7. Example alerts flag a >10 pp change in low-head-affinity share versus window 1, >5 pp logged reward drop, ESS fraction <20%, and cold slots <10%. Window 7 flags all except cold exposure (10% maintained). Thresholds are illustrative, not calibrated service objectives. A DR estimate under poor overlap has wider uncertainty and must not authorize promotion. The Phase 5 held-out relevance guardrail remains unsatisfied.

Proposed serving loop (design only, not a deployed backend):

1. Candidate retrieval → frozen ranker → eligibility gate → randomized slate policy.
2. Log impression ID, pseudonymous user/context version, policy and model versions, selected slate ID, precise action propensity, eligibility set, timestamp, and exposure counts; join delayed rewards with a fixed outcome horizon and deduplicate.
3. Validate log completeness, propensity support/calibration and assignment balance before OPE; use user-cluster uncertainty for recurrent users and time-separated outcome-model validation.
4. Shadow-test candidates, compare off-policy estimates with uncertainty and historical ranking/exposure guardrails, then run preregistered A/B with rollback rules. Monitor drift, data quality, guardrails and outcome delays. Never silently promote on synthetic gains.

Reproduce: `OPENBLAS_NUM_THREADS=2 python phase7.py`. The artifact preserves measured historical phases separately from simulated results, including per-regime truth, estimator bias/RMSE/coverage, first-run intervals, power curve and monitoring windows.

## Phase 6: adaptive recommendation intelligence (simulation)

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Phase 6 artifact](docs/phase6.json)

PRISM treats a complete top-10 recommendation slate as an action. Four frozen ranking actions share the trained Phase 4 pairwise weights and 10% minimum cold-item quota: reference, +0.5 normalized mid-popularity bonus, +0.5 tail bonus, and MMR 0.15. Historical ranking eligibility uses the original two earlier chronological validation windows only, requiring 95% of reference mean NDCG and 90% of reference cold recall. The final historical test remains diagnostic, never used for learning or the gate.

| Action | Mean validation NDCG | Validation cold recall | Eligible | Final NDCG | Final cold recall |
|---|---:|---:|:---:|---:|---:|
| Reference | 0.1066 | 0.0614 | yes | 0.1574 | 0.0530 |
| Mid discovery | 0.0399 | 0.0614 | no | 0.0516 | 0.0530 |
| Tail discovery | 0.1019 | 0.0614 | yes | 0.1476 | 0.0530 |
| Diverse | 0.1071 | 0.0263 | no | 0.1603 | 0.0606 |

The gate excludes mid discovery for relevance and MMR for earlier cold recall, despite MMR's favorable final diagnostic. The tail policy passes the earlier gate but misses the final 5% NDCG loss budget (Phase 5 finding). **Eligibility is not a deployment approval.** Every simulated slate reserves one new-item slot, but exposure is not the same as recall.

### Controlled synthetic feedback experiment

**No randomized feedback exists in MovieLens.** The simulator samples 751 training-known users with replacement, using seven observed pre-cutoff context/slate features (intercept, head affinity, normalized log activity, genre affinity, long-tail share, mid share and diversity). Hypothetical Bernoulli reward probabilities are an explicitly specified, clipped linear function of those features plus arm-specific biases and context interactions. In the drift scenario these coefficients change halfway through round 2,500; in the stationary scenario they remain fixed. No parameters are fit to actual clicks, conversion, ratings in the final test or business revenue. A reference, random, epsilon-greedy (0.1), UCB1, Beta(1,1) Thompson sampling and disjoint LinUCB (regularization 1, alpha 0.45) each learn from only the selected slate's binary feedback. Settings are illustrative, not tuned.

Twenty fixed seeds (100–119), 2,500 rounds each, six policies, two environments and two action sets yield 1.2 million simulated decisions, not independent customer observations. Policies share user arrivals and potential Bernoulli draws per seed, scenario and action set; the expected-regret oracle observes simulator probabilities and uses the same eligible action set as learners. Cumulative reward and expected regret are averaged across seeds. Paired 95% percentile bootstrap intervals resample the 20 seed-level reward differences (2,000 replicates); uncertainty is conditional on this synthetic environment, not a customer lift interval.

| Validation-gated policy | Stationary reward | Drift reward | Drift expected regret |
|---|---:|---:|---:|
| Reference | **33.30%** | 27.05% | 113.60 |
| Uniform random | 25.68% | 25.54% | 153.88 |
| Epsilon greedy | 32.30% | 26.76% | 120.39 |
| UCB1 | 31.73% | **28.71%** | **73.45** |
| Thompson sampling | 32.86% | 27.24% | 110.37 |
| LinUCB | 32.93% | 27.93% | 90.22 |

Gated UCB1 improves the simulated drift reward by 1.66 percentage points (paired seed bootstrap 95% interval +1.31 to +2.01 pp) versus the fixed reference, reducing expected regret 35.3%. In the stationary environment the fixed reference wins; LinUCB is the strongest adaptive strategy by simulated mean reward there. With all four arms available, LinUCB leads the drift scenario (28.19%, regret 93.94); regret is not directly comparable across different action sets because the oracle changes. Simulated rewards do not establish real-world effectiveness. No policy is automatically promoted; the next step is randomized exposure logging, propensity-aware off-policy evaluation and controlled experimentation with a real business reward definition.

Reproduce: `OPENBLAS_NUM_THREADS=2 python phase6.py`. The dashboard retains prior historical results and adds scenario/action-set controls, learning curves, paired intervals and exposure diagnostics.

## Phase 5: responsible personalization and catalog exposure

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Reproducible Phase 5 results](docs/phase5.json)

The Phase 4 pairwise ranker and 10% cold-item quota remain frozen. Training-only positive interaction counts partition the warm catalog into bottom 50% (tail), middle 30%, and top 20% (head); cold items are separate. Ties are deterministic. A normalized-score tail bonus is selected from six settings using the earlier 60–70% and 70–80% chronological validation windows, requiring at least 95% of the baseline mean NDCG and 90% of baseline cold recall. The selected boost of 0.50 has validation mean NDCG 0.1019 (floor 0.1012) and cold recall 0.0614. The final 80–100% test is not used for selection.

| Held-out metric @10 | Frozen Phase 4 policy | Phase 5 candidate |
|---|---:|---:|
| NDCG | 0.1574 | 0.1476 |
| Recall | 0.0890 | 0.0758 |
| Cold recall | 0.0530 | 0.0530 |
| Long-tail slot share | 0.10% | 14.90% |
| Catalog coverage | 7.91% | 9.27% |
| Mean novelty (bits) | 8.6621 | 9.3043 |
| Genre diversity | 0.6321 | 0.5897 |
| Exposure Gini | 0.9670 | 0.9623 |

**Release decision:** retain Phase 4 as the reference policy; do not automatically promote Phase 5. The candidate's 6.2% relative held-out NDCG decline exceeds the intended 5% budget, despite passing earlier validation. The test contains 98 users and 1,612 relevant events, with 41 cold positives across 22 users.

A paired, seeded 2,000-resample user bootstrap gives a 95% percentile interval of [-0.01974, -0.00064] for the NDCG difference (candidate minus baseline), and [+11.22, +18.37] percentage points for tail slot share. Cold recall difference is zero in this cohort; the small cold cohort limits generalizability. These intervals condition on fitted policies and do not include training or model-selection uncertainty.

The rank-discounted exposure audit finds that head items receive 82.35% of exposure while comprising 19.26% of the catalog; middle items constitute 28.78% of the catalog and 27.73% of held-out positive targets but receive no recommendation slots at K=10. The tail boost is therefore not a complete solution. The dashboard reports user-level activity and historical head-affinity segments with bootstrap intervals and sample sizes. These are behavioral, not protected-class segments; this is neither demographic fairness certification nor causal evidence of engagement or revenue impact. Historical ratings are not randomized exposure logs.

Reproduce: `OPENBLAS_NUM_THREADS=2 python phase5.py`. The JSON records validation candidates, held-out policy metrics, exposure tiers, segment estimates and paired intervals. Next: evaluate graded exposure allocation and additional chronological windows before considering real-user experimentation.

## Phase 4: pairwise learning-to-rank, sequential preferences and re-ranking

[Dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Phase 4 benchmark artifact](docs/phase4.json)

A linear pairwise ranker learns 8 training-only features using 12,895 positive-minus-negative feature pairs from the 40–50% and 50–60% chronological windows. Candidate features include popularity, item CF, SVD, long-horizon genre, recency-weighted genre and CF (14-day half-life), positive timestamp-group transitions and cold-item status. The objective is L2-regularized logistic pairwise loss. Explicit low ratings and sampled unobserved items are training negatives; unobserved items are not proven dislikes. All final candidates compete during evaluation, with rated items masked.

Two later rolling validation windows (60–70%, 70–80%) select quota and MMR (maximum marginal relevance) settings by mean cold recall, requiring at least 95% of the unmodified ranker's mean overall NDCG@10. User history and all item statistics are rebuilt for each cutoff. Final test remains the original 80–100% held-out ratings; no final labels are used for selection. Selected policy: **10% new-item quota, no MMR penalty**. Earlier-window mean NDCG 0.1066 vs floor 0.1048; mean cold recall 0.0614. MMR and quotas are deliberately separate levers. Quotas reserve remaining new-item slots late in list construction (nearest integer, ties-to-even); existing cold selections count toward the quota.

| Full-catalog model @10 | Overall NDCG | Known-item NDCG | New-item recall | New-item slots | Genre diversity |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.1533 | 0.1596 | 0.0000 | 0% | 0.7054 |
| SVD | 0.1635 | 0.1700 | 0.0000 | 0% | 0.7153 |
| Recent sequence | 0.1557 | 0.1623 | 0.0000 | 0% | 0.4194 |
| Pairwise ranker | 0.1655 | 0.1727 | 0.0000 | 0% | 0.6569 |
| Ranker + MMR 0.15 | **0.1698** | **0.1769** | 0.0000 | 0% | 0.7301 |
| Selected quota 10% | 0.1574 | 0.1628 | 0.0530 | 10% | 0.6321 |
| Quota 20% | 0.1488 | 0.1523 | 0.1076 | 20% | 0.6050 |
| Quota 30% | 0.1411 | 0.1436 | 0.1530 | 30% | 0.5649 |

The validation-selected quota raises new-movie recall from 0 to 5.30%, at a 4.9% relative overall NDCG cost. The 30% quota reaches 15.30% cold recall but costs 14.7% NDCG; the MMR-only policy yields the largest overall NDCG among the illustrated settings (exploratory test comparison, not validation-chosen). Neither proves business lift. The final test includes 98 training-known users, 1,612 positives, 95 warm-target users and 22 cold-target users (41 cold positives); groups overlap. Unlike Phase 2, warm-target metrics include cold candidates in the full catalog. New catalog metadata is assumed available at cutoff, and the cold validation cohorts are small (5 and 19 users); stability across additional windows is an open question.

Reproduce with `OPENBLAS_NUM_THREADS=2 python phase4.py`. All 15 candidate ranking settings and 3 depths are saved in the JSON; the interactive scatter shows the relevance–new item recall frontier rather than presenting a post-hoc policy as the validation winner.

## Phase 3: neural retrieval and cold-item benchmarking

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Phase 3 benchmark artifact](docs/phase3.json)

Two architectures are trained with NumPy, deterministic seed 42, Adam, binary cross-entropy, one sampled unobserved train-known negative per positive rating, learned 16-dimensional user/item embeddings and 32-unit ReLU towers. User features are mean normalized positive genre vectors and item features are normalized 19-genre vectors. Target genres are removed from the training user profile for the positive target. User and item ID dropout (15% and 25%) allow metadata-only inference for unseen IDs; their sentinel embeddings stay zero. The two-tower score is a dot product; neural collaborative filtering (NCF) uses an MLP on concatenated user/item tower vectors and their elementwise products. Neither is an approximate-nearest-neighbor service.

Training epochs are selected from 6 and 12 against the earlier chronological validation period; both selected 12. Refitting uses only the original 79,999 pre-test ratings. The 95-user warm test cohort and candidate catalog are unchanged.

| Warm model @10 | NDCG | Recall | Coverage |
|---|---:|---:|---:|
| Popularity | 0.1596 | 0.1078 | 0.0458 |
| Item cosine CF | 0.1500 | 0.0672 | 0.0743 |
| Genre content (Phase 2) | 0.0557 | 0.0295 | 0.1244 |
| SVD-16 | **0.1727** | 0.1043 | 0.1640 |
| ALS-16 | 0.1686 | **0.1113** | **0.2450** |
| Hybrid-0.75 | 0.1499 | 0.0691 | 0.0786 |
| Two-tower | 0.1608 | 0.0766 | 0.1238 |
| NCF | 0.1439 | 0.0698 | 0.0978 |

The deeper models do not beat the existing SVD/ALS baselines on warm relevance or catalog exposure. The Phase 3 genre baseline has slightly different floating-point tie ordering from Phase 2; the dashboard preserves Phase 2 numbers for direct warm comparison.

### Cold-item challenge

22 previously known users have 41 positive held-out ratings on 66 movies with no training interactions. Movie genre metadata is assumed to be available at evaluation time (actual historical catalog availability is not known). The cold-only pool and full-catalog pool are different evaluations.

| Model | Cold-only NDCG@10 | Cold-only Recall@10 | Full-catalog cold Recall@10 |
|---|---:|---:|---:|
| Popularity (cold scores all tied) | 0.2246 | 0.5424 | 0.0000 |
| Genre content | 0.2132 | 0.4076 | **0.0530** |
| Two-tower | **0.3506** | **0.6470** | 0.0000 |
| NCF | 0.3150 | 0.5561 | 0.0152 |

The two-tower model leads within the cold-only pool, but it retrieves no cold positives in the full catalog. This exposes a need for calibration, an exploration quota and a larger temporally validated benchmark; it is not evidence of production lift. Popularity's cold-only result reflects deterministic item-order tie-breaking, not learned popularity.

### Measured retrieval latency

Single-query CPU scoring with cached item vectors plus exact top-20 selection, 95 warm queries (not a server SLA):
- Two-tower P50 0.176 ms / P95 1.153 ms.
- NCF P50 0.474 ms / P95 2.385 ms.

The dashboard also displays a PCA scatter sample of 350 derived item embeddings, with training-known vs cold-item markers. Raw identifiers, titles, ratings and timestamps are not published.

Run `OPENBLAS_NUM_THREADS=2 python phase3.py` after obtaining the official archive. `verify_phase3.py` compares deterministic outputs, excluding local latency measurements and environment metadata.

## Phase 2: matrix factorization and cold-start evaluation

[Live dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Phase 2 benchmark artifact](docs/phase2.json)

The Phase 1 global final test cutoff is unchanged. A separate earlier training window of 60,000 ratings and validation window of 19,999 ratings select SVD rank (16 vs 32), implicit ALS rank (16 vs 32) and genre/CF hybrid weight (0.25, 0.50, 0.75) by warm NDCG@10. Selected ranks are 16 for both models and CF weight 0.75. Models are refitted on all 79,999 pre-test ratings.

| Warm model @10 | NDCG | Recall | Coverage | Genre diversity | Novelty (bits) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.1596 | 0.1078 | 0.0458 | 0.705 | 7.665 |
| Item cosine CF | 0.1500 | 0.0672 | 0.0743 | 0.724 | 7.904 |
| Genre content | 0.0557 | 0.0295 | 0.1244 | 0.119 | 10.921 |
| SVD-16 | **0.1727** | 0.1043 | 0.1640 | 0.705 | 8.475 |
| ALS-16 | 0.1686 | **0.1113** | **0.2450** | 0.696 | 9.076 |
| Hybrid-0.75 | 0.1499 | 0.0691 | 0.0786 | 0.595 | 8.016 |

SVD improves NDCG by 8.2% over popularity. ALS improves coverage by 5.35× and marginally improves recall. Genre-only retrieval improves novelty but is weak on relevance and within-list genre diversity. The tuned hybrid does not outperform the simpler collaborative baseline on NDCG.

### New-user onboarding

A separate zero-history population includes 192 previously unseen users and 9,637 eligible positives; the only valid non-personalized strategy is popularity. With chronologically prior onboarding ratings (first five or more if tied; average 5.67), the same 192 users have 9,007 later eligible positives. Within that onboarding cohort, all models use the same observed-history mask, candidate catalog and relevant future events.

| Onboarding model @10 | NDCG | Recall | Coverage |
|---|---:|---:|---:|
| Popularity | 0.3138 | 0.0775 | 0.0080 |
| Item cosine CF | **0.3416** | **0.1129** | 0.0761 |
| Genre content | 0.1416 | 0.0290 | 0.1949 |
| SVD-16 | 0.2935 | 0.1120 | 0.0959 |
| ALS-16 | 0.2282 | 0.0903 | 0.1120 |
| Hybrid-0.75 | 0.3260 | 0.1039 | 0.0903 |

Item CF improves NDCG about 8.9% and recall 45.7% versus the same-cohort popularity baseline. Zero-history and onboarding metrics are not directly comparable because target sets differ. Cold movies are excluded. Onboarding assumes a user supplies early ratings, rather than asserting all users will do so.

SVD uses randomized low-rank decomposition of the binary positive interaction matrix. ALS uses confidence-weighted implicit least squares (alpha=20, regularization=0.1, eight alternating epochs). Both support fold-in from early user feedback. The genre model uses normalized 19-genre vectors; hybrid combines normalized item CF and genre scores. Novelty is mean self-information from Laplace-smoothed training positive counts; diversity is average pairwise genre-cosine dissimilarity.

Recreate Phase 2 using the official archive:
```bash
OPENBLAS_NUM_THREADS=2 python phase2.py
```

Next: validate cold-item strategies and additional rolling time windows, quantify uncertainty, and test candidate retrieval latency.

## Phase 1: measured results

[Dashboard](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/docs/) · [Benchmark artifact](docs/results.json)

MovieLens 100K (100,000 observed ratings); a global 80/20 time split with ties assigned to test at 1998-03-07 02:21:09 UTC. Rating ≥4 defines relevance. Every unseen, train-known item is eligible for recommendation. No random negative sampling.

| Model | Precision@10 | Recall@10 | NDCG@10 | MRR@10 | MAP@10 | Hit rate@10 | Catalog coverage@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.1274 | 0.1078 | 0.1596 | 0.2407 | 0.0985 | 0.4947 | 0.0458 |
| Item cosine CF | 0.1326 | 0.0672 | 0.1500 | 0.2602 | 0.0979 | 0.3895 | 0.0743 |

**Interpretation:** Popularity wins on recall and NDCG at K=10; collaborative filtering improves precision, MRR and catalog coverage (62.2% relative expansion in coverage). Neither model dominates across all metrics. The popularity model remains a strong deployment baseline pending additional validation.

**Important selection limitation:** 79,999 training ratings and 20,001 held-out ratings; 751 training users, 1,616 training items, only 95 eligible warm evaluation users. Out of 11,303 positive test events, 9,691 involve users unseen in training, and another 41 involve new items for known users. The remaining 1,571 positive events (13.9%) are eligible. Warm results must not be extrapolated to cold users.

## Method

- Popularity: count of pre-cutoff positive ratings per item.
- Item CF: cosine similarity of binary item-positive vectors, with common-support shrinkage (co-occurrence / (co-occurrence + 10)); sum similarities to the user's positive history. Popularity breaks ties and handles empty positive profiles.
- All previously rated movies are masked, including low ratings. Deterministic item-index tie-breaks and a seed of 42 for the chart sample.
- Macro-average precision, recall, NDCG, MRR, MAP and hit rate for K=5/10/20; coverage is union of recommendations divided by training catalog size.
- Scatter plot: 350 warm held-out events mapped to derived user and item training activity counts. No raw identifiers, timestamps, ratings, or source data are included in the dashboard or repository.
- All metrics come from the actual original dataset. Raw archive SHA-256 is recorded in the benchmark JSON.

## Reproduce

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=2 python prism.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The official archive is downloaded locally if missing; use `--data` to provide the official ZIP. Run the dashboard from a web server rather than opening its HTML directly.

## Future production work (outside v1.0)

Prospective randomized evaluation on new data, availability-aware catalog integration, protected cloud serving, durable monitoring and signed artifacts. Historical ratings and simulated feedback are not causal evidence of business lift.

## Data and attribution

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), GroupLens Research, University of Minnesota. Research-use dataset; obtain permission for redistribution or commercial use. The raw dataset is not included.

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4), Article 19. https://doi.org/10.1145/2827872. No endorsement by GroupLens or the university is implied.

## Verification status

Normal CI checks model behavior, aggregate integrity, dashboard JavaScript, and Docker integration with a synthetic fixture. The full benchmark and browser workflow is manual and obtains the exact archive via a checksum-verified HTTPS fallback if the primary site fails. Independent Phase 9 CI reproduces its actual MovieLens replay. See [release audit](RELEASE_AUDIT.md) for the final local run and historical CI evidence. No scheduled runs, production traffic, or live API deployment are enabled.
