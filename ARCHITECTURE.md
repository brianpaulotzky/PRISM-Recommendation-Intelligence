# PRISM architecture — v1.0

```mermaid
flowchart TD
 A[MovieLens archive] --> B[SHA-256 / temporal split]
 B --> C[Baselines and matrix factorization]
 B --> D[Neural retrieval and ranker features]
 C --> E[Pairwise ranking / quota]
 D --> E
 E --> F[Offline quality and exposure gates]
 F --> G[Versioned cached recommendation lists]
 G --> H[Local FastAPI / Docker]
 H --> I[Local health metrics]
 B --> J[Historical retraining replay]
 J --> K[Shadow comparison / promotion gates]
 K --> L[Local version pointer / rollback]
 L --> H
 E --> M[Simulated bandits / causal experiments]
 I --> N[Aggregate reports]
 F --> N
 M --> N
 K --> N
 N --> O[Static GitHub Pages dashboard]
```

## Boundaries

- **Actual observations:** the checksum-pinned MovieLens data, chronological model evaluation, exposure metrics and historical retraining replay.
- **Synthetic feedback:** Phase 6 and 7 simulation; hypothetical rewards and logging probabilities.
- **Measured local execution:** Phase 8 HTTP requests and latency under a synthetic workload, Phase 9 local pointer and integration rollback.
- **Public surface:** Pages serves aggregate JSON and static charts; there is no deployed API and no interactive customer recommender. Raw ratings, user-specific lists and model artifacts remain local.

## Reproducibility

`prism.py` and `phase2.py`–`phase7.py` generate offline/simulated reports. `serving.build` and `serving.loadtest` produce and test a checksum-verified snapshot locally; `phase9.py` replays MLOps. `phase10.py` reads nine aggregate results, checks source/cohort consistency and creates the release leaderboard with SHA-256 source fingerprints. `tests/` includes rankers, registry, fault handling, artifact checks and browser smoke tests.

The release index is a derived view, not additional model training. Changes to previous phase reports must regenerate it; its source hashes are validated by the release tests.

## Production extension (not implemented)

A protected API gateway, feature/event store, signed artifact registry, durable observability and prospective A/B experiment would be required. The local pointer is single-writer, and switching it requires restarting the service; it does not hot-swap running processes. Deploy with staged canary/shadow routing and explicit approval policies rather than treating the historical challenger as a production promotion.
