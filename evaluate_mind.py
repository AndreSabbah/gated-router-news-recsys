import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
import random
import hashlib
from collections import defaultdict, Counter

from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from MIND import (
    load_mind_split,
    build_mind_user_features,
    parse_impressions,
    cluster_mind_users,
)

# Cluster default model (ClusterOracle)
CLUSTER_DEFAULT_MODEL = {
    "Easy Pleasers": "Pop",
    "Explorers": "Content",
    "New / Light Readers": "Pop",
    "Regulars": "Content",
    "Focused Readers": "Content",
}

CLUSTER_ALLOW_ROUTING = {
    "Easy Pleasers": True,
    "Explorers": True,
    "New / Light Readers": True,
    "Regulars": True,
    "Focused Readers": True,
}

# Router ensemble
from router_mind import get_weights_mind, weighted_rrf

warnings.simplefilter(action="ignore", category=FutureWarning)

# CONFIG
K_EVAL = 10
HISTORY_MAX = 50

# Pop (BASIC smoothed CTR)
POP_A = 1.0
POP_B = 20.0

# SVD
SVD_K = 50
SVD_ITEM_UNIVERSE_MODE = "all_train_top"   # {"head", "all_train_top"}
SVD_MAX_ITEMS = 50000

# EASE
EASE_TRAIN_ITEMS = 18000
EASE_L2 = 500.0
EASE_DTYPE = np.float32

HEAD_IMP_FRAC = 0.80
HEAD_HIST_FRAC = 0.20

# Train signals
ADD_TRAIN_IMP_POS = True
EXPO_SAMPLES_PER_IMPR = 10

# History used as "views" signal for CF
VIEW_DF_USE_HISTORY = True
VIEW_DF_INCLUDE_IMP_POS = True

# Content
TFIDF_MAX_FEATURES = 8000


UNDERSERVED_GATE = {}
# RAM safety (EASE)
def _get_available_ram_bytes():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _estimate_ease_ram_bytes(head_n: int, dtype_bytes: int = 4):
    n2 = head_n * head_n
    base = 2 * n2 * dtype_bytes
    return int(base * 3.0)

# UTILS
def ensure_user_id_column(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if "user_id" in df.columns:
        df = df.copy()
        df["user_id"] = df["user_id"].astype(str)
        return df
    if df.index.name == "user_id":
        out = df.reset_index()
        out["user_id"] = out["user_id"].astype(str)
        return out
    out = df.reset_index()
    if "user_id" not in out.columns:
        out = out.rename(columns={"index": "user_id"})
    out["user_id"] = out["user_id"].astype(str)
    return out


def deterministic_shuffle(lst, seed_tuple):
    s = "|".join(map(str, seed_tuple)).encode("utf-8")
    seed = int(hashlib.md5(s).hexdigest()[:8], 16)
    r = random.Random(seed)
    out = list(lst)
    r.shuffle(out)
    return out


def _pack_vocab(pack, key="item2idx"):
    if not pack or key not in pack or not isinstance(pack[key], dict):
        return set()
    return set(pack[key].keys())


def unscored_rate_in_topk(ranked_list, primary_scores, k):
    k = int(k)
    if k <= 0:
        return 1.0
    top = ranked_list[:k]
    if not top:
        return 1.0
    scored = [np.isfinite(primary_scores.get(x, float("-inf"))) for x in top]
    return 1.0 - float(np.mean(scored))


def _pick_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _top1_gap_from_scores(scores: dict, ranked: list):
    if ranked is None or len(ranked) < 2:
        return 0.0
    a = scores.get(ranked[0], float("-inf"))
    b = scores.get(ranked[1], float("-inf"))
    if not np.isfinite(a) or not np.isfinite(b):
        return 0.0
    return float(a - b)


def _standardize_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()

    # Candidate source columns
    hist_col = _pick_col(out, ["hist_len", "history_len", "history_size", "hist_size", "n_history", "num_history"])
    ent_col  = _pick_col(out, ["cat_entropy", "category_entropy", "entropy", "hist_entropy"])
    popb_col = _pick_col(out, ["pop_bias", "popularity_bias", "mainstream_bias", "pop_bias_hist"])


    # hist_len
    if "hist_len" not in out.columns:
        if hist_col is not None and hist_col in out.columns:
            out["hist_len"] = pd.to_numeric(out[hist_col], errors="coerce").fillna(0).astype(int)
        else:
            out["hist_len"] = 0

    # entropy
    if "entropy" not in out.columns:
        if ent_col is not None and ent_col in out.columns:
            out["entropy"] = pd.to_numeric(out[ent_col], errors="coerce").fillna(0.0).astype(float)
        else:
            out["entropy"] = 0.0

    # pop_bias
    if "pop_bias" not in out.columns:
        if popb_col is not None and popb_col in out.columns:
            out["pop_bias"] = pd.to_numeric(out[popb_col], errors="coerce").fillna(0.0).astype(float)
        else:
            out["pop_bias"] = 0.0  # <-- SAFE DEFAULT

    # Coverage columns
    if "cov_svd" not in out.columns:
        out["cov_svd"] = 0.0
    if "cov_ease" not in out.columns:
        out["cov_ease"] = 0.0

    # Final type enforcement
    out["hist_len"] = pd.to_numeric(out["hist_len"], errors="coerce").fillna(0).astype(int)
    out["entropy"]  = pd.to_numeric(out["entropy"], errors="coerce").fillna(0.0).astype(float)
    out["pop_bias"] = pd.to_numeric(out["pop_bias"], errors="coerce").fillna(0.0).astype(float)
    out["cov_svd"]  = pd.to_numeric(out["cov_svd"], errors="coerce").fillna(0.0).astype(float)
    out["cov_ease"] = pd.to_numeric(out["cov_ease"], errors="coerce").fillna(0.0).astype(float)

    return out



# underserved proxy + gate
def compute_train_baseline_hitk(
    beh_train: pd.DataFrame,
    user_type_map_train: dict,
    pop_score: dict,
    content_model,
    k: int = 10,
    max_impr_per_user: int = 5,
):
    """
    Underserved proxy:
      For each TRAIN user, estimate baseline hit@k of that cluster's DEFAULT model
      using TRAIN impressions only.
    """
    by_user = defaultdict(list)
    for idx, r in beh_train.iterrows():
        uid = str(r["user_id"])
        if uid in user_type_map_train:
            by_user[uid].append(idx)

    hit_mean = {}

    for uid, idxs in by_user.items():
        grp = str(user_type_map_train[uid])
        default_model = CLUSTER_DEFAULT_MODEL.get(grp, "Content")

        # Sampling for reproducibility(explorers)
        local_max = int(max_impr_per_user)
        if grp == "Explorers":
            local_max = max(local_max, 10)

        if len(idxs) > local_max:
            idxs = deterministic_shuffle(idxs, (uid, "train_proxy"))[:local_max]

        nd_sum = 0.0
        cnt = 0

        for idx in idxs:
            row = beh_train.loc[idx]
            cand, labs = parse_impressions(row["impressions"])
            if not cand:
                continue

            actual = [nid for nid, y in zip(cand, labs) if int(y) == 1]
            if not actual:
                continue

            if pd.notna(row.get("history", None)) and isinstance(row.get("history", None), str) and row[
                "history"].strip():
                seen = row["history"].split()[-HISTORY_MAX:]
            else:
                seen = []

            # Baseline ranking
            if default_model == "Pop":
                s_pop = {c: float(pop_score.get(str(c), 0.0)) for c in cand}
                rec = sorted(cand, key=lambda x: s_pop.get(x, 0.0), reverse=True)
            else:
                s_con = content_model.maxsim_scores(seen, cand)
                rec = sorted(cand, key=lambda x: s_con.get(x, float("-inf")), reverse=True)

            k_eff = min(int(k), len(rec))
            nd_sum += ndcg_at_k(rec, actual, k=k_eff)
            cnt += 1

        hit_mean[uid] = (nd_sum / cnt) if cnt > 0 else 0.0

    return hit_mean


def fit_underserved_gate_from_train(train_users: pd.DataFrame, quality_map: dict):
    """
    For each cluster:
      1) define underserved users = bottom 10% by baseline quality proxy
      2) compute correlation(quality, feature) on TRAIN only
      3) choose MOST NEGATIVELY correlated feature
      4) set threshold using median of underserved tail for that feature
    """
    FEATURES = ["hist_len", "entropy", "pop_bias", "cov_svd", "cov_ease"]
    gate = {}

    if train_users is None or train_users.empty:
        return gate
    if "User_Type" not in train_users.columns:
        return gate

    df = train_users.copy()
    df["baseline_q"] = df["user_id"].astype(str).map(quality_map).fillna(0.0).astype(float)

    for grp, gdf in df.groupby("User_Type"):
        q = gdf["baseline_q"].astype(float).values
        q_thr = float(np.quantile(q, 0.10))
        underserved = gdf[gdf["baseline_q"].astype(float) <= q_thr]

        if len(underserved) < 20:
            continue

        best_f = None
        best_corr = +1e9

        for f in FEATURES:
            x = gdf[f].astype(float).values
            if np.std(x) < 1e-12 or np.std(q) < 1e-12:
                continue
            corr = float(np.corrcoef(x, q)[0, 1])
            if np.isnan(corr):
                continue
            if corr < best_corr:
                best_corr = corr
                best_f = f

        if best_f is None:
            continue

        x_u = underserved[best_f].astype(float).values

        # stricter tail threshold -> lower route rate, clearer upside
        # deeper tail for Easy/Explorers (over-routing)
        STRICT_Q = 0.85 if str(grp) in {"Easy Pleasers", "Explorers"} else 0.70

        if best_corr < 0:
            direction = "high"
            thr = float(np.quantile(x_u, STRICT_Q))
        else:
            direction = "low"
            thr = float(np.quantile(x_u, 1.0 - STRICT_Q))
        if best_f == "entropy" and direction == "low":
            thr = max(thr, 0.05)

        gate[str(grp)] = {
            "feature": str(best_f),
            "corr": float(best_corr),
            "direction": str(direction),
            "thr": float(thr),
            "q10_quality": float(q_thr),
        }

    return gate

# Router gate (underserved gate + confidence)
def should_route_mind(
    cluster_name: str,
    hist_len: int,
    entropy: float,
    pop_bias: float,
    cov_svd: float,
    cov_ease: float,
    disagree: bool,
    default_gap: float,
    return_reason: bool = False,
):
    if not CLUSTER_ALLOW_ROUTING.get(cluster_name, False):
        if return_reason:
            return False, "routing_disabled"
        return False

    g = UNDERSERVED_GATE.get(str(cluster_name))
    if g is None:
        if return_reason:
            return False, "no_train_gate"
        return False

    # If the gate feature is basically uncorrelated with quality, don't trust it.
    if cluster_name == "Explorers":
        if abs(float(g.get("corr", 0.0))) < 0.01:
            if return_reason:
                return False, "gate_corr_too_small"
            return False
    elif cluster_name == "Easy Pleasers":
        if abs(float(g.get("corr", 0.0))) < 0.02:
            if return_reason:
                return False, "gate_corr_too_small"
            return False

    feat = g["feature"]
    x = {
        "hist_len": float(hist_len),
        "entropy": float(entropy),
        "pop_bias": float(pop_bias),
        "cov_svd": float(cov_svd),
        "cov_ease": float(cov_ease),
    }.get(feat, None)
    if x is None:
        if return_reason:
            return False, "gate_feat_missing"
        return False

    if g["direction"] == "high":
        in_tail = (x >= float(g["thr"]))
    else:
        in_tail = (x <= float(g["thr"]))

    # alternative usability: either CF coverage is non-trivial or history is enough for content
    cov_max = max(float(cov_svd), float(cov_ease))
    alt_usable = (cov_max >= 0.45) or (hist_len >= 3)

    # confidence proxy: if default model is very confident AND no disagreement, routing is risky
    low_conf = (float(default_gap) <= 0.02)

    # gentle tightening only where routing previously hurt (still train-only, no leakage)
    if cluster_name in {"Focused Readers", "Regulars"}:
        decision = bool(in_tail and alt_usable and (disagree and low_conf))
    elif cluster_name in {"Easy Pleasers", "Explorers"}:
        # tighten: require clear upside signals for these high-volume clusters
        decision = bool(in_tail and alt_usable and (disagree and low_conf))
    else:
        # keep softer rule for New/Light as agreed
        decision = bool(in_tail and alt_usable and (disagree or low_conf))

    if return_reason:
        if not in_tail:
            return False, f"not_in_underserved_tail({feat},{g['direction']},{g['thr']:.4f})"
        if not alt_usable:
            return False, "alt_not_usable"

        strict = (cluster_name in {"Focused Readers", "Regulars"})
        if strict:
            if not disagree:
                return False, "need_disagree"
            if not low_conf:
                return False, "need_low_conf"
            return True, f"UNDERSERVED_GATE_STRICT({feat},{g['direction']},{g['thr']:.4f})"
        else:
            if not (disagree or low_conf):
                return False, "no_disagree_and_high_conf"
            return True, f"UNDERSERVED_GATE({feat},{g['direction']},{g['thr']:.4f})"

    return decision

# TRAIN-FIT thresholds for router weights (unchanged)
def build_router_thresholds_mind(train_users: pd.DataFrame) -> dict:
    if train_users is None or train_users.empty or "User_Type" not in train_users.columns:
        return {}

    hist_col = _pick_col(train_users, ["hist_len", "history_len", "history_size", "hist_size", "n_history", "num_history"])
    ent_col  = _pick_col(train_users, ["cat_entropy", "category_entropy", "entropy", "hist_entropy"])
    popb_col = _pick_col(train_users, ["pop_bias", "popularity_bias", "mainstream_bias", "pop_bias_hist"])

    thr_router = {}
    for g, df_g in train_users.groupby("User_Type"):
        t = {}

        if hist_col:
            x = pd.to_numeric(df_g[hist_col], errors="coerce").dropna().astype(float)
            if len(x) > 0:
                t["p10_hist"] = float(np.percentile(x, 10))
                t["p90_hist"] = float(np.percentile(x, 90))

        if ent_col:
            x = pd.to_numeric(df_g[ent_col], errors="coerce").dropna().astype(float)
            if len(x) > 0:
                t["p10_entropy"] = float(np.percentile(x, 10))
                t["p90_entropy"] = float(np.percentile(x, 90))

        if popb_col:
            x = pd.to_numeric(df_g[popb_col], errors="coerce").dropna().astype(float)
            if len(x) > 0:
                t["p90_popbias"] = float(np.percentile(x, 90))

        thr_router[str(g)] = t

    return thr_router


# Basic POP
def build_train_pop_ctr(beh_train: pd.DataFrame, a: float = 1.0, b: float = 20.0):
    a = float(a)
    b = float(b)

    item_imp = {}
    item_clk = {}

    for _, r in beh_train.iterrows():
        cand, labs = parse_impressions(r["impressions"])
        if not cand:
            continue

        for nid in cand:
            nid = str(nid)
            item_imp[nid] = item_imp.get(nid, 0) + 1

        for nid, y in zip(cand, labs):
            if int(y) == 1:
                nid = str(nid)
                item_clk[nid] = item_clk.get(nid, 0) + 1

    keys = set(item_imp) | set(item_clk)
    pop = {}
    for nid in keys:
        imp = float(item_imp.get(nid, 0))
        clk = float(item_clk.get(nid, 0))
        pop[nid] = float((clk + a) / (imp + a + b))
    return pop


# Metrics
def ndcg_at_k(recs, actual, k=10):
    if not actual:
        return 0.0
    actual_set = set(actual)
    dcg = 0.0
    for i, it in enumerate(recs[:k]):
        if it in actual_set:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(actual_set), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def zeroprop_from_ndcgs(vals):
    if not vals:
        return 0.0
    return float(np.mean(np.array(vals) == 0.0))


# Oracles
def compute_oracles_from_records(records, models, groups):
    overall_means = {}
    for m in models:
        vals = [r["ndcg"][m] for r in records]
        overall_means[m] = float(np.mean(vals)) if vals else 0.0
    best_global = max(overall_means, key=overall_means.get) if overall_means else models[0]

    best_by_cluster = {}
    for g in groups:
        g_recs = [r for r in records if r["grp"] == g]
        if not g_recs:
            best_by_cluster[g] = best_global
            continue
        means = {m: float(np.mean([r["ndcg"][m] for r in g_recs])) for m in models}
        best_by_cluster[g] = max(means, key=means.get)

    by_user = {}
    for r in records:
        by_user.setdefault(r["uid"], []).append(r)

    best_by_user = {}
    for uid, u_recs in by_user.items():
        means = {m: float(np.mean([rr["ndcg"][m] for rr in u_recs])) for m in models}
        best_by_user[uid] = max(means, key=means.get)

    oracle_names = ["ModelOracle", "ClusterOracle", "UserOracle"]
    oracle_results = {o: {g: [] for g in groups} for o in oracle_names}

    for r in records:
        g = r["grp"]
        uid = r["uid"]
        oracle_results["ModelOracle"][g].append(r["ndcg"][best_global])
        oracle_results["ClusterOracle"][g].append(r["ndcg"][best_by_cluster[g]])
        oracle_results["UserOracle"][g].append(r["ndcg"][best_by_user[uid]])

    return oracle_results, best_global, best_by_cluster, best_by_user, overall_means


# Output Tables
def build_results_table(results, counts, title, model_order=None):
    clusters = [c for c in sorted(counts.keys()) if counts[c] > 0]
    if not clusters:
        print(f"\n[{title}] No rows to print (all clusters N=0).")
        return pd.DataFrame()

    models = model_order if model_order else list(results.keys())
    rows = []
    for g in clusters:
        row = {"Cluster": g, "N": int(counts[g])}
        for m in models:
            vals = results[m].get(g, [])
            nd = float(np.mean(vals)) if vals else 0.0
            zp = zeroprop_from_ndcgs(vals)
            row[m] = f"{nd:.4f} / {zp:.3f}"
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Cluster")
    width = 110
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)
    print(df.to_string())
    print("=" * width)
    return df

# Head universe
def build_cf_head_universe(
    beh_train: pd.DataFrame,
    head_n: int,
    imp_frac: float = 0.80,
    hist_frac: float = 0.20
) -> list:
    imp_counts = {}
    hist_counts = {}

    for _, r in beh_train.iterrows():
        cand, labs = parse_impressions(r["impressions"])
        for nid in cand:
            imp_counts[nid] = imp_counts.get(nid, 0) + 1

        hist = r.get("history", None)
        if isinstance(hist, str) and hist.strip():
            for nid in hist.strip().split()[-HISTORY_MAX:]:
                hist_counts[nid] = hist_counts.get(nid, 0) + 1

        if ADD_TRAIN_IMP_POS:
            for nid, y in zip(cand, labs):
                if int(y) == 1:
                    hist_counts[nid] = hist_counts.get(nid, 0) + 3

    n_imp_target = int(head_n * imp_frac)

    imp_sorted = [nid for nid, _ in sorted(imp_counts.items(), key=lambda x: x[1], reverse=True)]
    hist_sorted = [nid for nid, _ in sorted(hist_counts.items(), key=lambda x: x[1], reverse=True)]

    head, seen = [], set()

    for nid in imp_sorted:
        if nid not in seen:
            head.append(nid); seen.add(nid)
        if len(head) >= n_imp_target:
            break

    for nid in hist_sorted:
        if nid not in seen:
            head.append(nid); seen.add(nid)
        if len(head) >= head_n:
            return head[:head_n]

    for nid in imp_sorted:
        if nid not in seen:
            head.append(nid); seen.add(nid)
        if len(head) >= head_n:
            return head[:head_n]

    return head[:head_n]


# Train interactions
def build_train_view_df(
    beh_train: pd.DataFrame,
    expo_samples_per_impr: int = 0,
    use_history: bool = True,
    include_imp_pos: bool = True,
):
    view_sets = {}

    for row_idx, r in beh_train.iterrows():
        uid = str(r["user_id"])
        view_sets.setdefault(uid, set())

        if use_history:
            hist = r.get("history", None)
            if isinstance(hist, str) and hist.strip():
                view_sets[uid].update(hist.strip().split()[-HISTORY_MAX:])

        cand, labs = parse_impressions(r["impressions"])

        if ADD_TRAIN_IMP_POS and include_imp_pos and cand:
            for nid, y in zip(cand, labs):
                if int(y) == 1:
                    view_sets[uid].add(nid)

        if expo_samples_per_impr and cand:
            imp_id = r.get("impression_id", row_idx)
            sampled = deterministic_shuffle(cand, (uid, imp_id))[:expo_samples_per_impr]
            view_sets[uid].update(sampled)

    view_rows = [(u, it) for u, s in view_sets.items() for it in s]
    view_df = pd.DataFrame(view_rows, columns=["user_id", "item_id"])
    return view_df


def build_svd_item_universe(view_df: pd.DataFrame, head_items: list,
                           mode: str = "head", max_items: int = 50000) -> list:
    if not head_items:
        head_items = []
    mode = (mode or "head").lower().strip()
    if mode == "head":
        return list(head_items)

    if view_df is None or view_df.empty:
        return list(head_items)

    max_items = int(max_items) if max_items else 0
    if max_items <= 0:
        return list(head_items)

    top = list(view_df["item_id"].value_counts().index[:max_items])

    out, seen = [], set()
    for nid in head_items:
        if nid not in seen:
            out.append(nid); seen.add(nid)
    for nid in top:
        if nid not in seen:
            out.append(nid); seen.add(nid)
    return out


# SVD
def train_svd_items(view_df, item_universe: list, k=SVD_K):
    if view_df is None or view_df.empty or not item_universe:
        return None

    df = view_df[view_df["item_id"].isin(item_universe)].copy()
    if df.empty:
        return None

    user_cat = df["user_id"].astype("category")
    item_cat = pd.Categorical(df["item_id"], categories=item_universe, ordered=False)

    u_codes = user_cat.cat.codes
    i_codes = item_cat.codes

    X = csr_matrix(
        (np.ones(len(df), dtype=np.float64), (u_codes, i_codes)),
        shape=(len(user_cat.cat.categories), len(item_universe)),
        dtype=np.float64
    )

    k_eff = min(int(k), min(X.shape) - 1)
    if k_eff < 1:
        return None

    _, _, Vt = svds(X, k=k_eff)
    V = Vt.T
    item2idx = {it: i for i, it in enumerate(item_universe)}
    return {"V": V, "item2idx": item2idx}


def score_svd_foldin(seen_ids, candidate_ids, svd_pack):
    scores = {nid: float("-inf") for nid in candidate_ids}
    if not svd_pack:
        return scores

    V, item2idx = svd_pack["V"], svd_pack["item2idx"]
    seen_idx = [item2idx[n] for n in seen_ids if n in item2idx]
    if not seen_idx:
        return scores

    prof = V[seen_idx].sum(axis=0)
    prof /= (np.linalg.norm(prof) + 1e-9)

    for nid in candidate_ids:
        j = item2idx.get(nid)
        if j is not None:
            scores[nid] = float(prof @ V[j])
    return scores


# EASE
def train_ease_fixed_items(inter_df: pd.DataFrame, head_items: list, l2=EASE_L2):
    if inter_df is None or inter_df.empty or not head_items:
        return None

    df = inter_df[inter_df["item_id"].isin(head_items)].copy()
    if df.empty:
        return None

    dtype = EASE_DTYPE
    l2 = float(l2)

    u_cat = df["user_id"].astype("category")
    i_cat = pd.Categorical(df["item_id"], categories=head_items, ordered=False)

    u_codes = u_cat.cat.codes
    i_codes = i_cat.codes

    X = csr_matrix(
        (np.ones(len(df), dtype=dtype), (u_codes, i_codes)),
        shape=(len(u_cat.cat.categories), len(head_items)),
        dtype=dtype
    )

    G = (X.T @ X).toarray().astype(dtype, copy=False)
    diag = np.arange(G.shape[0])
    G[diag, diag] += np.array(l2, dtype=dtype)

    P = np.linalg.inv(G).astype(dtype, copy=False)
    del G

    d = np.diag(P).astype(dtype, copy=False)
    B = -P / d[:, None]
    np.fill_diagonal(B, 0.0)
    del P, d

    item2idx = {it: i for i, it in enumerate(head_items)}
    return {"B": B, "item2idx": item2idx}


def score_ease_from_history(seen_ids, candidate_ids, ease_pack):
    scores = {nid: float("-inf") for nid in candidate_ids}
    if not ease_pack:
        return scores

    B, item2idx = ease_pack["B"], ease_pack["item2idx"]
    seen_idx = [item2idx[n] for n in seen_ids if n in item2idx]
    if not seen_idx:
        return scores

    svec = B[seen_idx].sum(axis=0)
    for nid in candidate_ids:
        j = item2idx.get(nid)
        if j is not None:
            scores[nid] = float(svec[j])
    return scores


# CONTENT
class MindContentTFIDF:
    def __init__(self, news_train_df: pd.DataFrame, news_all_df: pd.DataFrame):

        news_train_df = news_train_df.fillna("")
        news_all_df = news_all_df.fillna("")

        train_text = (news_train_df["title"].astype(str) + " " + news_train_df["category"].astype(str)).tolist()
        all_text = (news_all_df["title"].astype(str) + " " + news_all_df["category"].astype(str)).tolist()

        self.vec = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, stop_words="english")
        self.vec.fit(train_text)               # FIT ONLY ON TRAIN  (no leakage)
        self.X = self.vec.transform(all_text)  # TRANSFORM ALL

        self.id2row = {nid: i for i, nid in enumerate(news_all_df["news_id"].astype(str).tolist())}

    def maxsim_scores(self, hist, cands):
        scores = {nid: float("-inf") for nid in cands}
        h_idx = [self.id2row[n] for n in hist if n in self.id2row]
        c_idx = [self.id2row[n] for n in cands if n in self.id2row]
        if not h_idx or not c_idx:
            return scores
        sims = cosine_similarity(self.X[c_idx], self.X[h_idx], dense_output=True)
        mx = np.asarray(sims.max(axis=1)).reshape(-1)
        valid_cands = [nid for nid in cands if nid in self.id2row]
        for nid, s in zip(valid_cands, mx):
            scores[nid] = float(s)
        return scores


# Main evaluation
def evaluate_mind():
    global UNDERSERVED_GATE

    print("\nRUNNING MIND AUDIT")

    beh_train, news_train = load_mind_split(".", "train", max_rows=None)
    beh_val, news_val = load_mind_split(".", "val", max_rows=None)

    news_all = (
        pd.concat([news_train, news_val], ignore_index=True)
        .drop_duplicates(subset=["news_id"], keep="first")
        .reset_index(drop=True)
    )

    # EASE head sizing
    avail = _get_available_ram_bytes()
    head_n = int(EASE_TRAIN_ITEMS)
    if avail is not None:
        need = _estimate_ease_ram_bytes(head_n, dtype_bytes=np.dtype(EASE_DTYPE).itemsize)
        while head_n > 300 and need > 0.90 * avail:
            head_n = int(head_n * 0.8)
            need = _estimate_ease_ram_bytes(head_n, dtype_bytes=np.dtype(EASE_DTYPE).itemsize)
    else:
        print(f"[EASE] psutil not found; using head_n={head_n} without RAM auto-scaling")

    # head universe
    head_items = build_cf_head_universe(
        beh_train, head_n=head_n, imp_frac=HEAD_IMP_FRAC, hist_frac=HEAD_HIST_FRAC
    )
    head_set = set(head_items)

    # train view dfs
    view_df_ease = build_train_view_df(
        beh_train,
        expo_samples_per_impr=0,
        use_history=VIEW_DF_USE_HISTORY,
        include_imp_pos=VIEW_DF_INCLUDE_IMP_POS,
    )

    view_df_svd = build_train_view_df(
        beh_train,
        expo_samples_per_impr=EXPO_SAMPLES_PER_IMPR,
        use_history=VIEW_DF_USE_HISTORY,
        include_imp_pos=VIEW_DF_INCLUDE_IMP_POS,
    )

    # Pop
    pop_score = build_train_pop_ctr(beh_train=beh_train, a=POP_A, b=POP_B)

    # SVD/EASE
    svd_items = build_svd_item_universe(view_df_svd, head_items, mode=SVD_ITEM_UNIVERSE_MODE, max_items=SVD_MAX_ITEMS)
    svd_pack = train_svd_items(view_df_svd, item_universe=svd_items, k=SVD_K)

    ease_pack = train_ease_fixed_items(view_df_ease, head_items=head_items, l2=EASE_L2)

    # Content
    content = MindContentTFIDF(news_train, news_all)

    # Clustering
    print("Building TRAIN user features (for thresholds)...")
    train_users = ensure_user_id_column(
        build_mind_user_features(
            beh_train, news_all,     # ok for feature lookup; no labels outside train used here
            head_set=head_set,
            pop_map=pop_score,
            use_labels=True,
        )
    )
    train_users = _standardize_feature_columns(train_users)

    ctr_train_map = dict(zip(train_users["user_id"], pd.to_numeric(train_users.get("ctr", 0.0), errors="coerce").fillna(0.0).astype(float)))

    print("Fitting rule thresholds on TRAIN users (MIND.py)...")
    train_users, thr = cluster_mind_users(train_users)
    thr_router = build_router_thresholds_mind(train_users)

    print("[GATE] Computing TRAIN-only baseline quality proxy (hit@10 of cluster-default)...")
    user_type_map_train = dict(zip(train_users["user_id"].astype(str), train_users["User_Type"].astype(str)))
    quality_map = compute_train_baseline_hitk(
        beh_train=beh_train,
        user_type_map_train=user_type_map_train,
        pop_score=pop_score,
        content_model=content,
        k=10,
        max_impr_per_user=5,
    )

    UNDERSERVED_GATE = fit_underserved_gate_from_train(train_users, quality_map=quality_map)


    # VAL features
    print("Building VAL user features...")
    val_users = ensure_user_id_column(
        build_mind_user_features(
            beh_val, news_all,
            head_set=head_set,
            pop_map=pop_score,
            use_labels=False,
        )
    )
    val_users = _standardize_feature_columns(val_users)

    val_users["ctr_train"] = val_users["user_id"].map(ctr_train_map).fillna(0.0).astype(float)
    val_users["ctr"] = val_users["ctr_train"]

    val_users, _ = cluster_mind_users(val_users, thresholds=thr)

    user_type_map = dict(zip(val_users["user_id"].astype(str), val_users["User_Type"].astype(str)))
    print("Cluster sizes (VAL users):")
    print(val_users["User_Type"].value_counts())

    groups = list(val_users["User_Type"].value_counts().index)

    # maps for val loop
    entropy_map = dict(zip(val_users["user_id"].astype(str), val_users["entropy"].astype(float))) if "entropy" in val_users.columns else {}
    popbias_map = dict(zip(val_users["user_id"].astype(str), val_users["pop_bias"].astype(float))) if "pop_bias" in val_users.columns else {}

    # Evaluation
    models = ["Pop", "SVD", "EASE", "Content", "RouterEnsemble", "GatedRouter"]

    results = {m: {g: [] for g in groups} for m in models}
    n = {g: 0 for g in groups}
    records = []

    ease_vocab = _pack_vocab(ease_pack, "item2idx")
    svd_vocab = _pack_vocab(svd_pack, "item2idx")

    dropped_no_user = dropped_no_pos = dropped_empty = 0

    # Counter
    gate_route_count = Counter()
    gate_total_count = Counter()
    gate_reason_count = defaultdict(Counter)
    gate_path_count = defaultdict(Counter)

    delta_routed_by_cluster = defaultdict(list)
    weight_rule_counts = defaultdict(Counter)

    def _infer_weight_rule(hist_len, entropy, pop_bias, cov_svd, cov_ease, thr_for_cluster):
        t = thr_for_cluster or {}
        p10_hist = t.get("p10_hist", 3)
        p90_hist = t.get("p90_hist", 30)
        p10_ent  = t.get("p10_entropy", 0.5)
        p90_ent  = t.get("p90_entropy", 1.5)
        p90_popb = t.get("p90_popbias", 0.7)
        cov = max(float(cov_svd), float(cov_ease))

        if hist_len <= p10_hist:
            return "M1_hist<=p10"
        if cov < 0.45:
            return "M2_cov<0.45"
        if entropy >= p90_ent:
            return "M3_entropy>=p90"
        if (entropy <= p10_ent) or (pop_bias >= p90_popb):
            return "M4_lowEnt_or_highPopBias"
        if (hist_len >= p90_hist) and (cov >= 0.55):
            return "M5_hist>=p90_and_cov>=0.55"
        return "M0_default"

    for row_idx, row in tqdm(beh_val.iterrows(), total=len(beh_val), desc="Evaluating", ncols=100):
        uid = str(row["user_id"])
        grp = user_type_map.get(uid)
        if grp is None:
            dropped_no_user += 1
            continue

        cand, labs = parse_impressions(row["impressions"])
        if not cand:
            dropped_empty += 1
            continue

        actual = [nid for nid, y in zip(cand, labs) if int(y) == 1]
        if not actual:
            dropped_no_pos += 1
            continue

        if pd.notna(row.get("history", None)) and isinstance(row.get("history", None), str) and row["history"].strip():
            seen = row["history"].split()[-HISTORY_MAX:]
        else:
            seen = []

        cand = deterministic_shuffle(cand, (uid, row.get("impression_id", row_idx)))
        k_eff = min(K_EVAL, len(cand))

        # scores
        s_pop = {c: float(pop_score.get(str(c), 0.0)) for c in cand}
        s_con = content.maxsim_scores(seen, cand)
        s_svd = score_svd_foldin(seen, cand, svd_pack)
        s_ease = score_ease_from_history(seen, cand, ease_pack)

        # ranks
        rec_pop = sorted(cand, key=lambda x: s_pop.get(str(x), 0.0), reverse=True)
        rec_con = sorted(cand, key=lambda x: s_con.get(x, float("-inf")), reverse=True)
        rec_svd = sorted(cand, key=lambda x: s_svd.get(x, float("-inf")), reverse=True)
        rec_ease = sorted(cand, key=lambda x: s_ease.get(x, float("-inf")), reverse=True)

        # coverage
        cov_svd = (sum(1 for x in cand if x in svd_vocab) / float(len(cand))) if svd_vocab else 0.0
        cov_ease = (sum(1 for x in cand if x in ease_vocab) / float(len(cand))) if ease_vocab else 0.0

        # base ndcgs
        nd_pop = ndcg_at_k(rec_pop, actual, k=k_eff)
        nd_con = ndcg_at_k(rec_con, actual, k=k_eff)
        nd_svd = ndcg_at_k(rec_svd, actual, k=k_eff)
        nd_ease = ndcg_at_k(rec_ease, actual, k=k_eff)

        # user features
        hist_len = int(len(seen))
        entropy = float(entropy_map.get(uid, 0.0))
        pop_bias = float(popbias_map.get(uid, 0.0))
        top1 = [rec_pop[0], rec_con[0], rec_svd[0], rec_ease[0]]
        disagree = (len(set(top1)) >= 3)

        # RouterEnsemble
        w = get_weights_mind(
            cluster_name=str(grp),
            hist_len=hist_len,
            entropy=entropy,
            pop_bias=pop_bias,
            cov_svd=float(cov_svd),
            cov_ease=float(cov_ease),
            thr=thr_router
        )
        ranked_lists_all = {"Pop": rec_pop, "Content": rec_con, "SVD": rec_svd, "EASE": rec_ease}
        rec_router = weighted_rrf(cand, ranked_lists_all, w, k=50)
        nd_router = ndcg_at_k(rec_router, actual, k=k_eff)

        rule = _infer_weight_rule(hist_len, entropy, pop_bias, cov_svd, cov_ease, thr_router.get(str(grp), {}))
        weight_rule_counts[str(grp)][rule] += 1

        # Cluster default ranking
        default_model = CLUSTER_DEFAULT_MODEL.get(str(grp), "Content")
        default_ranked = {"Pop": rec_pop, "Content": rec_con, "SVD": rec_svd, "EASE": rec_ease}[default_model]

        # confidence proxy: top1 gap of default model
        if default_model == "Pop":
            default_gap = _top1_gap_from_scores({str(k): v for k, v in s_pop.items()}, rec_pop)
        else:
            default_gap = _top1_gap_from_scores(s_con, rec_con)

        # Gate decision (underserved tail + confidence)
        use_router, reason = should_route_mind(
            cluster_name=str(grp),
            hist_len=hist_len,
            entropy=entropy,
            pop_bias=pop_bias,
            cov_svd=cov_svd,
            cov_ease=cov_ease,
            disagree=disagree,
            default_gap=default_gap,
            return_reason=True,
        )

        gate_total_count[str(grp)] += 1
        if use_router:
            gate_route_count[str(grp)] += 1
        gate_reason_count[str(grp)][reason] += 1

        # GATED ROUTER: route -> RouterEnsemble
        if not use_router:
            rec_gated = default_ranked[:50]
            gate_path_count[str(grp)][f"DEFAULT->{default_model}"] += 1
        else:
            rec_gated = rec_router[:50]
            gate_path_count[str(grp)]["ROUTED->RouterEnsemble"] += 1

        nd_gated = ndcg_at_k(rec_gated, actual, k=k_eff)
        nd_default = nd_con if default_model == "Content" else nd_pop
        delta = float(nd_gated - nd_default) if use_router else 0.0

        # routed-only uplift vs cluster default
        default_nd = nd_con if default_model == "Content" else nd_pop
        if use_router:
            delta_routed_by_cluster[str(grp)].append(nd_gated - default_nd)

        # collect results
        results["Pop"][grp].append(nd_pop)
        results["Content"][grp].append(nd_con)
        results["SVD"][grp].append(nd_svd)
        results["EASE"][grp].append(nd_ease)
        results["RouterEnsemble"][grp].append(nd_router)
        results["GatedRouter"][grp].append(nd_gated)
        n[grp] += 1

        # oracle record (base only)
        records.append({
            "uid": uid,
            "grp": grp,
            "ndcg": {"Pop": nd_pop, "SVD": nd_svd, "EASE": nd_ease, "Content": nd_con},
        })

    build_results_table(results, n, "MIND — BASE MODELS + ROUTER (NDCG@10 / ZeroProp@10)", model_order=models)

    # Gate Routing: rates + reasons
    TOPK = 2
    width = 120
    print("\n" + "-" * width)
    print("GATE ROUTING RATES + RULE FIRINGS".center(width))
    print("-" * width)

    for g in sorted(groups):
        total = int(gate_total_count.get(g, 0))
        if total == 0:
            continue
        routed = int(gate_route_count.get(g, 0))
        rate = routed / total
        print(f"{g:20s} route_rate={rate:.3f} ({routed}/{total})")

        top_reasons = gate_reason_count[g].most_common(TOPK)
        if top_reasons:
            rtxt = ", ".join([f"{k}:{v}" for k, v in top_reasons])
            print(f"  top reasons: {rtxt}")

        top_paths = gate_path_count[g].most_common(TOPK)
        if top_paths:
            ptxt = ", ".join([f"{k}:{v}" for k, v in top_paths])
            print(f"  top paths:   {ptxt}")

    # ROUTED-ONLY UPLIFT
    print("\n" + "-" * width)
    print("MIND — ROUTED ONLY: (GatedRouted - ClusterDefault) NDCG@10 DELTA".center(width))
    print("-" * width)
    for g in sorted(groups):
        total = int(gate_total_count.get(g, 0))
        if total == 0:
            continue

        vals = delta_routed_by_cluster.get(g, [])
        if vals:
            vals = np.asarray(vals, dtype=float)
            pos_rate = float(np.mean(vals > 0.0))
            print(
                f"{g:20s} mean_delta={vals.mean():+.5f} "f"std={vals.std():.5f}  pos%={pos_rate:.3f}  N={len(vals)}"
            )
        else:
            print(f"{g:20s} (no routed impressions)")
    print("-" * width)

    # Router weight rule firings
    print("\n" + "-" * width)
    print("Router Weight Rule Firings (M0–M5)".center(width))
    print("-" * width)
    for g in sorted(groups):
        total = int(gate_total_count.get(g, 0))
        if total == 0:
            continue
        cnt = weight_rule_counts.get(g, Counter())
        if not cnt:
            continue
        parts = [f"{k}:{v}" for k, v in cnt.most_common(TOPK)]
        print(f"{g:20s} " + ", ".join(parts))

    # ORACLES
    if records:
        oracle_results, best_global, best_by_cluster, best_by_user, overall_means = \
            compute_oracles_from_records(records, models=["Pop", "SVD", "EASE", "Content"], groups=groups)

        print("\n[MIND] ModelOracle picked:", best_global, "with overall means:", overall_means)
        print("[MIND] ClusterOracle picks:")
        for g in sorted(groups):
            print(f"  - {g}: {best_by_cluster[g]}")

        build_results_table(
            oracle_results,
            n,
            "MIND — ORACLES (NDCG@10 / ZeroProp@10)",
            model_order=["ModelOracle", "ClusterOracle", "UserOracle"],
        )
    else:
        print("[MIND] No evaluation records collected; cannot compute oracles.")



if __name__ == "__main__":
    evaluate_mind()
