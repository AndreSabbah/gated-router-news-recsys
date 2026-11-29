import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# Data Loading
def load_mind_split(base_path, split_name="train", max_rows=None):
    if split_name == "train":
        candidates = ["data_train", "train", "MINDsmall_train"]
    elif split_name in ["val", "dev"]:
        candidates = ["data_val", "val", "dev", "MINDsmall_dev"]
    else:
        candidates = [split_name]

    found_folder = None
    for folder in candidates:
        full_path = os.path.join(base_path, folder)
        if os.path.exists(full_path):
            found_folder = folder
            break

    if found_folder is None:
        found_folder = candidates[0]

    beh_path = os.path.join(base_path, found_folder, "behaviors.tsv")
    news_path = os.path.join(base_path, found_folder, "news.tsv")

    print(f"Loading {split_name} from: {beh_path}")

    if not os.path.exists(beh_path):
        print(f"   [ERROR] File not found: {beh_path}")
        print(f"   [DEBUG] base_path: {os.path.abspath(base_path)}")
        raise FileNotFoundError(f"Cannot find behaviors file: {beh_path}")

    cols_beh = ["impression_id", "user_id", "time", "history", "impressions"]
    cols_news = [
        "news_id", "category", "subcategory", "title", "abstract", "url",
        "title_entities", "abstract_entities"
    ]

    beh_df = pd.read_csv(beh_path, sep="\t", names=cols_beh, nrows=max_rows)

    if os.path.exists(news_path):
        print(f"Loading news from: {news_path}")
        news_df = pd.read_csv(news_path, sep="\t", names=cols_news)
    else:
        fallback_news = os.path.join(base_path, "data_train", "news.tsv")
        if os.path.exists(fallback_news):
            print(f"Loading news from fallback: {fallback_news}")
            news_df = pd.read_csv(fallback_news, sep="\t", names=cols_news)
        else:
            print("   [WARNING] News file not found. Content features may be empty.")
            news_df = pd.DataFrame(columns=cols_news)

    return beh_df, news_df


def parse_impressions(impr_str):
    if pd.isna(impr_str):
        return [], []
    cands, labels = [], []
    for x in str(impr_str).split():
        nid, label = x.split("-")
        cands.append(nid)
        labels.append(int(label))
    return cands, labels


# Feature Engineering
def build_mind_user_features(
    behaviors_df: pd.DataFrame,
    news_df: pd.DataFrame,
    head_set=None,  # for diagnostics only
    pop_map=None,
    use_labels=True,
    recent_days=7,
    history_max=50,
):

    print("   -> Aggregating basic counts...")

    behaviors_df = behaviors_df.copy()

    def get_imp_stats(row):
        cands, labs = parse_impressions(row["impressions"])
        imp_size = len(cands)
        clicks = int(np.sum(labs)) if (use_labels and labs) else 0
        return imp_size, clicks

    stats = behaviors_df.apply(get_imp_stats, axis=1, result_type="expand")
    behaviors_df[["imp_size", "clicks"]] = stats

    user_stats = behaviors_df.groupby("user_id").agg(
        num_impressions=("impression_id", "count"),
        num_clicks=("clicks", "sum"),
        total_cands=("imp_size", "sum"),
        history=("history", "first"),
    )

    user_stats["ctr"] = user_stats["num_clicks"] / (user_stats["total_cands"] + 1e-9)

    # recent activity ratio from timestamps
    recent_ratio = pd.Series(0.0, index=user_stats.index)
    if "time" in behaviors_df.columns:
        t = pd.to_datetime(behaviors_df["time"], errors="coerce")
        behaviors_df["_time"] = t
        if behaviors_df["_time"].notna().any():
            last_t = behaviors_df.groupby("user_id")["_time"].transform("max")
            cutoff = last_t - pd.to_timedelta(recent_days, unit="D")

            is_recent = behaviors_df["_time"] >= cutoff
            recent_cnt = is_recent.groupby(behaviors_df["user_id"]).transform("sum")
            total_cnt = behaviors_df.groupby("user_id")["_time"].transform("count").replace(0, np.nan)

            per_row_ratio = (recent_cnt / total_cnt).fillna(0.0)
            recent_ratio = per_row_ratio.groupby(behaviors_df["user_id"]).first()

    user_stats["recent_activity_ratio"] = recent_ratio.reindex(user_stats.index).fillna(0.0)

    print("   -> Analyzing history categories + diagnostics (overlap/pop bias)...")

    news_cat_map = news_df.set_index("news_id")["category"].to_dict() if not news_df.empty else {}
    head_set = set(head_set) if head_set is not None else set()
    pop_map = pop_map if pop_map is not None else {}
    pop_default = 0.0

    hist_len = []
    uniq_hist_len = []
    entropies = []
    dom_ratios = []
    uniq_cats = []

    # diagnostics
    head_overlap_rate = []
    has_head_overlap = []
    avg_hist_pop = []
    tail_frac = []

    if pop_map:
        pops = np.array(list(pop_map.values()), dtype=float)
        tail_threshold = np.quantile(pops, 0.25)
    else:
        tail_threshold = 0.0

    for uid, row in tqdm(user_stats.iterrows(), total=len(user_stats)):
        h = row.get("history", None)
        if pd.isna(h) or not str(h).strip():
            hist = []
        else:
            hist = str(h).split()[-history_max:]

        hset = set(hist)
        hist_len.append(len(hist))
        uniq_hist_len.append(len(hset))

        # categories
        if hist and news_cat_map:
            cats = [news_cat_map.get(nid, "unknown") for nid in hist]
            vc = pd.Series(cats).value_counts(normalize=True)
            entropies.append(float(-(vc * np.log(vc + 1e-9)).sum()))
            dom_ratios.append(float(vc.iloc[0]))
            uniq_cats.append(int(vc.size))
        else:
            entropies.append(0.0)
            dom_ratios.append(0.0)
            uniq_cats.append(0)

        # overlap diagnostic
        if hist and head_set:
            ov = sum(1 for nid in hist if nid in head_set)
            r = float(ov) / float(len(hist))
            head_overlap_rate.append(r)
            has_head_overlap.append(1.0 if ov > 0 else 0.0)
        else:
            head_overlap_rate.append(0.0)
            has_head_overlap.append(0.0)

        # popularity bias diagnostic (NOT used for clustering)
        if hist and pop_map:
            pops_h = np.array([pop_map.get(nid, pop_default) for nid in hist], dtype=float)
            avg_hist_pop.append(float(pops_h.mean()))
            tail_frac.append(float(np.mean(pops_h <= tail_threshold)))
        else:
            avg_hist_pop.append(0.0)
            tail_frac.append(0.0)

    user_stats["history_length"] = hist_len
    user_stats["unique_history"] = uniq_hist_len

    user_stats["category_entropy"] = entropies
    user_stats["dominant_category_ratio"] = dom_ratios
    user_stats["unique_categories"] = uniq_cats

    # diagnostics
    user_stats["head_overlap_rate"] = head_overlap_rate
    user_stats["has_head_overlap"] = has_head_overlap
    user_stats["avg_hist_pop"] = avg_hist_pop
    user_stats["tail_frac"] = tail_frac

    user_stats = user_stats.fillna(0.0)
    return user_stats


# Rule-Based Clusters (TRAIN-FIT Thresholds)
MIND_RULE_CLUSTER_ORDER = [
    "New / Light Readers",
    "Focused Readers",
    "Easy Pleasers",
    "Explorers",
    "Regulars",
]
MIND_RULE_CLUSTER_TO_ID = {name: i for i, name in enumerate(MIND_RULE_CLUSTER_ORDER)}


def fit_mind_rule_thresholds(train_user_df: pd.DataFrame) -> dict:
    """
    Compute clustering thresholds on TRAIN users only
    """
    df = train_user_df.copy()

    hist = df.get("history_length", pd.Series(0, index=df.index)).fillna(0.0)
    ctr  = df.get("ctr", pd.Series(0.0, index=df.index)).fillna(0.0)
    dom  = df.get("dominant_category_ratio", pd.Series(0.0, index=df.index)).fillna(0.0)
    ent  = df.get("category_entropy", pd.Series(0.0, index=df.index)).fillna(0.0)

    thr = {
        "p10_hist": float(hist.quantile(0.10)),
        "p25_hist": float(hist.quantile(0.25)),
        "p75_hist": float(hist.quantile(0.75)),

        "p75_ctr":  float(ctr.quantile(0.75)),

        "p75_dom":  float(dom.quantile(0.75)),

        "p25_ent":  float(ent.quantile(0.25)),
        "p75_ent":  float(ent.quantile(0.75)),
    }
    return thr


def assign_mind_rule_types(df: pd.DataFrame, thr: dict) -> pd.Series:
    """
    5 model-agnostic clusters:
      1) New / Light Readers (short history)
      2) Focused Readers (high dominant category AND low entropy)
      3) Easy Pleasers (high CTR)
      4) Explorers (high entropy AND long history)
      5) Regulars (everyone else)
    """
    out = pd.Series("Regulars", index=df.index)  # default bucket

    hist = df.get("history_length", pd.Series(0.0, index=df.index)).fillna(0.0)
    ctr  = df.get("ctr", pd.Series(0.0, index=df.index)).fillna(0.0)
    dom  = df.get("dominant_category_ratio", pd.Series(0.0, index=df.index)).fillna(0.0)
    ent  = df.get("category_entropy", pd.Series(0.0, index=df.index)).fillna(0.0)

    # 1) New / Light Readers: cold-start (short history)
    cold = (hist <= thr["p10_hist"])
    out[cold] = "New / Light Readers"

    # 2) Focused Readers: high dominant category + low entropy + enough history
    focused = (hist >= thr["p25_hist"]) & (dom >= max(thr["p75_dom"], 0.60)) & (ent <= thr["p25_ent"])
    out[focused & ~cold] = "Focused Readers"

    # 3) Easy Pleasers: high CTR (override regulars)
    easy = (ctr >= thr["p75_ctr"])
    out[easy & ~cold & (out != "Focused Readers")] = "Easy Pleasers"

    # 4) Explorers: high entropy + long history (power users)
    explorers = (ent >= thr["p75_ent"]) & (hist >= thr["p75_hist"])
    out[explorers & ~cold & (out != "Focused Readers") & (out != "Easy Pleasers")] = "Explorers"

    # 5) everyone else stays Regulars
    return out


def cluster_mind_users(df: pd.DataFrame, thresholds: dict = None, fit_on: pd.DataFrame = None):
    """
    Rule-based clustering.

    - If thresholds is provided: use it (recommended for val/test).
    - Else if fit_on is provided: fit thresholds on fit_on, apply to df.
    - Else: fit thresholds on df itself (OK for train visualization; avoid for val if strict).

    Returns: (df_out, thresholds)
    """
    if thresholds is None:
        base = fit_on if fit_on is not None else df
        thresholds = fit_mind_rule_thresholds(base)

    df_out = df.copy()
    df_out["User_Type"] = assign_mind_rule_types(df_out, thresholds)
    df_out["cluster"] = (
        df_out["User_Type"]
        .map(MIND_RULE_CLUSTER_TO_ID)
        .fillna(MIND_RULE_CLUSTER_TO_ID["Regulars"])
        .astype(int)
    )
    return df_out, thresholds

