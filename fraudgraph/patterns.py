"""Pattern discovery: class association rules (FP-Growth) and fraud clustering (HDBSCAN)."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FRAUD_ITEM = "FRAUD"
AMOUNT_BINS = [0, 25, 50, 100, 200, 500, np.inf]
AMOUNT_LABELS = ["amt<25", "amt 25-50", "amt 50-100", "amt 100-200", "amt 200-500", "amt>500"]
HOUR_LABELS = ["hour 0-5", "hour 6-11", "hour 12-17", "hour 18-23"]


def build_items(df, top_domains=8):
    """Discretise each transaction into one item per attribute."""
    items = pd.DataFrame(index=df.index)
    items["amount"] = pd.cut(df["TransactionAmt"], AMOUNT_BINS, labels=AMOUNT_LABELS,
                             include_lowest=True).astype(str)
    hour = (df["TransactionDT"].to_numpy(np.int64) // 3600) % 24
    items["hour"] = np.array(HOUR_LABELS, dtype=object)[hour // 6]
    for col, name in (("ProductCD", "product"), ("card4", "network"), ("card6", "card type"),
                      ("DeviceType", "device")):
        if col in df.columns:
            items[name] = name + "=" + df[col].astype("object").fillna("none").astype(str)
    if "P_emaildomain" in df.columns:
        dom = df["P_emaildomain"].astype("object")
        top = dom.value_counts().index[:top_domains]
        dom = dom.where(dom.isin(top) | dom.isna(), "other").fillna("none").astype(str)
        items["email"] = "email=" + dom
    return items


def mine_fraud_rules(df, y, rows, cfg):
    """Class association rules with fraud as the consequent.

    FP-Growth runs on all labeled training rows (fraud and legitimate), so support,
    confidence and lift are measured against the full population.
    """
    from mlxtend.frequent_patterns import fpgrowth

    items = build_items(df.loc[rows])
    onehot = pd.get_dummies(items, prefix="", prefix_sep="", dtype=bool)
    onehot[FRAUD_ITEM] = (np.asarray(y)[rows] == 1)
    base = float(onehot[FRAUD_ITEM].mean())
    min_support = cfg.rule_min_fraud_support * base

    freq = fpgrowth(onehot, min_support=min_support, use_colnames=True,
                    max_len=cfg.rule_max_antecedent + 1)
    support = {frozenset(s): v for s, v in zip(freq["itemsets"], freq["support"])}

    rules = []
    for itemset, sup in support.items():
        if FRAUD_ITEM not in itemset or len(itemset) < 2:
            continue
        ante = itemset - {FRAUD_ITEM}
        conf = sup / support[ante]
        rules.append({
            "antecedent": " & ".join(sorted(ante)),
            "n_items": len(ante),
            "fraud_coverage": sup / base,          # share of all fraud cases the rule covers
            "confidence": conf,                    # fraud rate among matching transactions
            "lift": conf / base,
            "matching_transactions": int(round(support[ante] * len(onehot))),
            "_set": ante,
        })
    rules = [r for r in rules if r["lift"] >= cfg.rule_min_lift]

    # Drop a rule when a shorter rule on a subset of its items is at least as confident.
    by_set = {r["_set"]: r["confidence"] for r in rules}
    kept = []
    for r in rules:
        redundant = any(s < r["_set"] and c >= r["confidence"] for s, c in by_set.items())
        if not redundant:
            kept.append({k: v for k, v in r.items() if k != "_set"})
    table = pd.DataFrame(kept, columns=["antecedent", "n_items", "fraud_coverage", "confidence",
                                        "lift", "matching_transactions"])
    table = table.sort_values(["lift", "fraud_coverage"], ascending=False).reset_index(drop=True)
    summary = {
        "rows_mined": int(len(onehot)),
        "base_fraud_rate": base,
        "frequent_itemsets": int(len(freq)),
        "rules_before_filtering": int(len(rules)),
        "rules_kept": int(len(table)),
        "highest_lift": float(table["lift"].max()) if len(table) else None,
        "top_rule": table.loc[0, "antecedent"] if len(table) else None,
    }
    return table, summary


CLUSTER_FEATURES = ["amt_log", "hour", "C1", "C2", "C13", "C14", "D1", "D15", "dist1",
                    "uk_cnt_1d", "uk_cnt_7d", "uk_prior_cnt", "uk_secs_since_prev",
                    "uk_amt_ratio_prior_mean", "has_identity", "ProductCD_code", "card6_code"]


def cluster_fraud(feats, df, rows, cfg):
    """HDBSCAN over the fraud cases, on scaled engineered features reduced with PCA."""
    cols = [c for c in CLUSTER_FEATURES if c in feats.columns]
    x = feats.loc[rows, cols].to_numpy(np.float64)
    x = np.sign(x) * np.log1p(np.abs(x))
    med = np.nanmedian(x, axis=0)
    x = np.where(np.isnan(x), np.where(np.isnan(med), 0.0, med), x)
    x = StandardScaler().fit_transform(x)
    k = min(10, x.shape[1], max(len(x) - 1, 1))
    z = PCA(n_components=k, random_state=cfg.seed).fit_transform(x)

    try:                                   # scikit-learn 1.3+ ships HDBSCAN; older versions need the hdbscan package
        from sklearn.cluster import HDBSCAN
    except ImportError:
        from hdbscan import HDBSCAN
    min_size = max(cfg.hdbscan_min_cluster_size, int(cfg.hdbscan_min_cluster_frac * len(z)))
    labels = HDBSCAN(min_cluster_size=min_size, min_samples=10).fit_predict(z)

    sub = df.loc[rows]
    profile = []
    for lab in sorted(set(labels)):
        m = labels == lab
        part = sub[m]
        profile.append({
            "cluster": "noise" if lab == -1 else int(lab),
            "fraud_cases": int(m.sum()),
            "median_amount": float(part["TransactionAmt"].median()),
            "top_product": part["ProductCD"].mode().iat[0] if "ProductCD" in part and len(part) else None,
            "share_with_identity": float(part["has_identity"].mean()),
            "median_prior_txns_on_user_key": float(np.nanmedian(feats.loc[rows, "uk_prior_cnt"].to_numpy()[m]))
            if "uk_prior_cnt" in feats.columns and m.any() else None,
        })
    n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
    summary = {
        "fraud_cases_clustered": int(len(labels)),
        "clusters": n_clusters,
        "noise_cases": int((labels == -1).sum()),
        "noise_share": float((labels == -1).mean()),
        "min_cluster_size": int(min_size),
        "features_used": cols,
    }
    return pd.DataFrame(profile), labels, summary
