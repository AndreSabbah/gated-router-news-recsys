# Cluster-Aware Gated Router for News Recommendation

**Selective ensembling on the MIND dataset:** instead of always blending recommenders, a gate decides
*per impression* whether a user is under-served by their default model, and only then routes them to an ensemble.
Well-served users are left untouched.

Course project, AI-based Recommendation Systems (Research Track), University of Haifa. Grade: 95.
This repository contains my component of a joint project that extended
Vandenbroucke et al. (RecSys '25), *Beyond One-Size-Fits-All*, on user heterogeneity in news recommendation.

---

## Results (MIND-small, ~50K users, validation split)

| Metric | Value |
|---|---|
| Impressions routed by the gate | **12.1%** |
| NDCG@10 uplift on routed impressions | **+2.94%** |
| Overall NDCG@10 | 0.3429 → **0.3441** |
| ZeroProp@10 (complete misses) | **−0.55%** |

The gain comes from improving a targeted minority of impressions without harming the majority.

---

## How it works

```
behaviors.tsv / news.tsv
        │
        ▼
1. User feature engineering ── CTR, category entropy, dominant-category ratio,
        │                       recency ratio, history length, CF coverage
        ▼
2. Rule-based segmentation ─── 5 user types (thresholds fitted on TRAIN only)
        │                       New/Light · Focused · Easy Pleasers · Explorers · Regulars
        ▼
3. Four base rankers ───────── Popularity (Bayesian-smoothed CTR)
        │                       Content (TF-IDF max-similarity to history)
        │                       SVD (truncated SVD, history fold-in)
        │                       EASE (closed-form item-item, RAM-aware sizing)
        ▼
4. Router ensemble ─────────── cluster-aware weighted Reciprocal Rank Fusion
        │                       (weights from history length, entropy, popularity bias, coverage)
        ▼
5. Underserved gate ────────── route to the ensemble ONLY if:
        │                       • user falls in the cluster's under-served tail, AND
        │                       • the base rankers disagree, AND
        │                       • the default model has low confidence
        ▼
6. Evaluation ──────────────── per-cluster NDCG@10, ZeroProp@10, routed-only uplift,
                                Model / Cluster / User oracles
```

### The gate (core contribution)
Fitted on the **training split only** (no leakage):
1. For each cluster, estimate every user's baseline quality: the NDCG@10 of the cluster's default model on their training impressions.
2. Define **under-served** users as the bottom 10% of baseline quality.
3. Pick the feature most negatively correlated with quality (from history length, entropy, popularity bias, SVD/EASE coverage) and set a threshold from the under-served tail.
4. At inference, route an impression only when the user is in that tail **and** the top-1 picks of the base rankers disagree (≥3 distinct) **and** the default model's top-1 score gap is small (≤ 0.02).

Ranks, not scores, are fused (RRF) because the four models score on incompatible scales.

---

## Repository structure

```
├── evaluate_mind.py    # end-to-end pipeline: models, gate, evaluation
├── router_mind.py      # weighted RRF + cluster-aware weight rules
├── MIND.py             # data loading, user features, rule-based clustering
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

### Data (not included)
Download **MIND-small** from https://msnews.github.io/ and place the files as:

```
data_train/behaviors.tsv
data_train/news.tsv
data_val/behaviors.tsv
data_val/news.tsv
```

## Run

From the project root:

```bash
python evaluate_mind.py
```

The script prints per-cluster NDCG@10 / ZeroProp@10 for every model, gate routing rates and reasons,
routed-only uplift, and oracle comparisons.

## Tech
Python · pandas · NumPy · SciPy (sparse SVD) · scikit-learn (TF-IDF) · tqdm · psutil
