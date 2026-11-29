import numpy as np

def ranks_from_list(ranked_items):
    """Return dict item->1-based rank."""
    return {it: r for r, it in enumerate(ranked_items, start=1)}

def weighted_rrf(candidates, ranked_lists, weights, k=50):
    # precompute ranks for each model
    rank_maps = {m: ranks_from_list(lst) for m, lst in ranked_lists.items()}

    scores = {}
    for it in candidates:
        s = 0.0
        for m, w in weights.items():
            if w <= 0:
                continue
            r = rank_maps.get(m, {}).get(it, None)
            if r is None:
                continue
            s += float(w) / float(k + r)
        scores[it] = s

    return sorted(candidates, key=lambda x: scores.get(x, 0.0), reverse=True)

def clip01(x):
    return max(0.0, min(1.0, float(x)))

def normalize_weights(w):
    s = sum(max(0.0, float(v)) for v in w.values())
    if s <= 0:
        return w
    return {k: float(v)/s for k, v in w.items()}

# router: weights from outlier rules + coverage gating
def get_weights_mind(
    cluster_name: str,
    hist_len: int,
    entropy: float,
    pop_bias: float,
    cov_svd: float,
    cov_ease: float,
    thr: dict,
    return_rule: bool = False,
):
    # cluster default (ClusterOracle)
    cluster_default = {
        "Easy Pleasers": "Pop",
        "New / Light Readers": "Pop",
        "Explorers": "Content",
        "Regulars": "Content",
        "Focused Readers": "Content",
    }.get(cluster_name, "Content")

    def _default_mix(default_model: str, w_default: float, w_other: float):
        if default_model == "Pop":
            return {"Pop": w_default, "Content": w_other, "SVD": 0.0, "EASE": 0.0}
        else:
            return {"Content": w_default, "Pop": w_other, "SVD": 0.0, "EASE": 0.0}

    def _split_cf(total_cf: float):
        a = max(0.0, float(cov_svd))
        b = max(0.0, float(cov_ease))
        s = a + b
        if s <= 1e-9:
            return 0.0, 0.0
        return total_cf * (a / s), total_cf * (b / s)

    c = cluster_name
    t = thr.get(c, {}) if isinstance(thr, dict) else {}

    p10_hist = t.get("p10_hist", 3)
    p90_hist = t.get("p90_hist", 30)
    p10_ent  = t.get("p10_entropy", 0.5)
    p90_ent  = t.get("p90_entropy", 1.5)
    p90_popb = t.get("p90_popbias", 0.7)

    hist_len = int(hist_len)
    entropy = float(entropy)
    pop_bias = float(pop_bias)
    cov_max = max(float(cov_svd), float(cov_ease))

    # M1: cold start / light history
    if hist_len <= p10_hist:
        w = normalize_weights(_default_mix(cluster_default, 0.75, 0.25))
        return (w, "M1_hist<=p10") if return_rule else w

    # M2: CF coverage low
    if cov_max < 0.45:
        w = normalize_weights(_default_mix(cluster_default, 0.75, 0.25))
        return (w, "M2_cov<0.45") if return_rule else w

    # M3: high-entropy outlier
    # cluster-aware: if default is Content, lean Content more if default is Pop, lean Pop more
    if entropy >= p90_ent:
        if cluster_default == "Content":
            # explorers/regulars-like: mostly Content, small CF, tiny Pop
            w_svd, w_ease = _split_cf(0.15)
            w = normalize_weights({"Content": 0.70, "Pop": 0.15, "SVD": w_svd, "EASE": w_ease})
        else:
            # pop-default clusters: still allow Content/CF, but keep Pop strong
            w_svd, w_ease = _split_cf(0.10)
            w = normalize_weights({"Pop": 0.55, "Content": 0.35, "SVD": w_svd, "EASE": w_ease})
        return (w, "M3_entropy>=p90") if return_rule else w

    # M4: mainstream outlier (low entropy)
    if (entropy <= p10_ent) or (pop_bias >= p90_popb):
        if cluster_default == "Content":
            # we don’t over-inject Pop for content-default clusters
            w_svd, w_ease = _split_cf(0.15)
            w = normalize_weights({"Content": 0.60, "Pop": 0.25, "SVD": w_svd, "EASE": w_ease})
        else:
            # pop-default clusters: Pop-heavy
            w_svd, w_ease = _split_cf(0.20)
            w = normalize_weights({"Pop": 0.65, "Content": 0.15, "SVD": w_svd, "EASE": w_ease})
        return (w, "M4_lowEnt_or_highPopBias") if return_rule else w

    # M5: heavy history + good coverage -> CF earns weight
    # split CF by per-model coverage
    if (hist_len >= p90_hist) and (cov_max >= 0.55):
        w_svd, w_ease = _split_cf(0.50)
        if cluster_default == "Content":
            w = normalize_weights({"Content": 0.35, "Pop": 0.15, "SVD": w_svd, "EASE": w_ease})
        else:
            w = normalize_weights({"Pop": 0.35, "Content": 0.15, "SVD": w_svd, "EASE": w_ease})
        return (w, "M5_hist>=p90_and_cov>=0.55") if return_rule else w

    # Default: cluster-aware, with tiny CF
    w_svd, w_ease = _split_cf(0.10)
    if cluster_default == "Content":
        w = normalize_weights({"Content": 0.70, "Pop": 0.20, "SVD": w_svd, "EASE": w_ease})
    else:
        w = normalize_weights({"Pop": 0.70, "Content": 0.20, "SVD": w_svd, "EASE": w_ease})
    return (w, "M0_default") if return_rule else w