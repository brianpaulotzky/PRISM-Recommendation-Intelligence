# PRISM — Personalized Recommendation Intelligence

PRISM is a reproducible offline recommendation benchmark for companies interested in improving content or product discovery. It measures ranking quality and catalog exposure before a business invests in more complex personalization. It does not claim a measured engagement, conversion or revenue lift.

## Phase 1: measured results

[Dashboard (GitHub Pages once enabled)](https://brianpaulotzky.github.io/PRISM-Recommendation-Intelligence/) · [Benchmark artifact](docs/results.json)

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

## What's next

1. Cold-start evaluation for new users/items and earlier chronological validation for model selection.
2. Matrix factorization, hybrid content and collaborative retrieval; compare on a fixed held-out benchmark.
3. Roll-forward validation, uncertainty intervals and diversity/novelty measures.
4. Measurement design for an online recommendation A/B experiment.

Historical explicit ratings are not causal evidence of exposure or business value. Unrated items are unobserved, not proven negatives. No production latency or revenue benchmark has been measured.

## Data and attribution

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), GroupLens Research, University of Minnesota. Research-use dataset; obtain permission for redistribution or commercial use. The raw dataset is not included.

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4), Article 19. https://doi.org/10.1145/2827872. No endorsement by GroupLens or the university is implied.

## Verification status

Normal CI checks model unit behavior, committed result integrity, and dashboard JS syntax. The separate **PRISM full benchmark and browser validation** workflow is manually dispatched and requires access to the official data source and Playwright browser downloads. Local full-data runs produced identical JSON; the first two hosted reruns encountered TLS certificate verification failures downloading GroupLens data. Browser smoke validation has not yet completed. Do not interpret normal CI as a successful fresh dataset or browser rerun.
