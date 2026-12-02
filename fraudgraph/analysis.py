"""Statistics and interpretation for the final evaluation.

Bootstrap confidence intervals, paired model comparisons, McNemar's test,
SHAP attribution (LightGBM's exact TreeSHAP), comparison of SHAP with the mined
rules, error analysis by segment, and explained example cases.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from .patterns import build_items

GROUP_NAMES = {
    "base": "Transaction and card attributes",
    "userkey": "User-key history",
    "label": "Label history",
    "graph": "Graph structure",
}

# Which model features carry each attribute that the rule miner uses.
RULE_ATTRIBUTE_FEATURES = {
    "amount": ["TransactionAmt", "amt_log", "amt_cents"],
    "hour": ["hour"],
    "product": ["ProductCD_code"],
    "network": ["card4_code"],
    "card type": ["card6_code"],
    "device": ["DeviceType_code"],
    "email": ["P_emaildomain_freq", "te_P_emaildomain"],
}


def bootstrap(y, preds, pairs, n_boot, seed):
    """Percentile confidence intervals for PR AUC and ROC AUC, on shared resamples.

    `preds` maps a model key to scores. `pairs` lists (a, b) keys; the PR AUC
    difference a - b is computed on the same resample each time, so the interval
    for the difference accounts for the two models being scored on the same rows.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    keys = list(preds)
    ap = {k: [] for k in keys}
    auc = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for k in keys:
            ap[k].append(average_precision_score(yb, preds[k][idx]))
            auc[k].append(roc_auc_score(yb, preds[k][idx]))
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"n_boot": n_boot, "models": {}, "pairs": []}
    for k in keys:
        out["models"][k] = {"pr_auc_ci": interval(ap[k]), "roc_auc_ci": interval(auc[k])}
    for a, b in pairs:
        if a in preds and b in preds:
            diff = np.array(ap[a]) - np.array(ap[b])
            out["pairs"].append({
                "a": a, "b": b,
                "pr_auc_difference": float(average_precision_score(y, preds[a]) - average_precision_score(y, preds[b])),
                "ci": interval(diff),
                "share_of_resamples_where_a_wins": float((diff > 0).mean()),
            })
    return out


def mcnemar(y, pred_a, pred_b, fpr=0.01):
    """McNemar's test on the decisions two models make at a 1% false positive rate."""
    y = np.asarray(y)

    def correct(p):
        p = np.asarray(p, dtype=np.float64)
        return (p > np.quantile(p[y == 0], 1 - fpr)) == (y == 1)

    ca, cb = correct(pred_a), correct(pred_b)
    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = only_a + only_b
    if n == 0:
        p_value, method = 1.0, "no discordant decisions"
    elif n < 25:
        p_value, method = float(stats.binomtest(only_a, n, 0.5).pvalue), "exact binomial"
    else:
        chi2 = (abs(only_a - only_b) - 1) ** 2 / n
        p_value, method = float(stats.chi2.sf(chi2, 1)), "chi-square with continuity correction"
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p_value, "method": method}


def feature_group(name, groups):
    if name.startswith("g_"):
        return "label" if name.endswith("_fraud_rate") else "graph"
    for key in ("userkey", "label"):
        if name in groups[key]:
            return key
    return "base"


def shap_attribution(booster, x, cols, groups, sample, seed):
    """Mean absolute SHAP value per feature and per feature group (log-odds units)."""
    rng = np.random.default_rng(seed)
    rows = np.arange(len(x)) if len(x) <= sample else np.sort(rng.choice(len(x), sample, replace=False))
    contrib = booster.predict(x[rows], pred_contrib=True)[:, :-1]
    mean_abs = np.abs(contrib).mean(axis=0)
    table = pd.DataFrame({"feature": cols, "mean_abs_shap": mean_abs,
                          "group": [feature_group(c, groups) for c in cols]})
    table = table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    total = float(table["mean_abs_shap"].sum()) or 1.0
    shares = table.groupby("group")["mean_abs_shap"].sum() / total
    group_share = {GROUP_NAMES[g]: float(shares.get(g, 0.0)) for g in GROUP_NAMES}
    return table, group_share, int(len(rows))


def rules_vs_shap(rules, shap_tables, top_rules=20):
    """For each attribute the rules use: how often it appears in the top rules, and its best SHAP rank."""
    top = rules.head(top_rules)
    rows = []
    for attribute, features in RULE_ATTRIBUTE_FEATURES.items():
        prefix = "amt" if attribute == "amount" else attribute
        uses = int(sum(any(item.startswith(prefix) for item in a.split(" & ")) for a in top["antecedent"]))
        row = {"attribute": attribute, "rules_using_it": uses, "rules_considered": int(len(top))}
        for protocol, table in shap_tables.items():
            ranks = table.loc[table["feature"].isin(features), "rank"]
            row[f"best_shap_rank_{protocol}"] = int(ranks.min()) if len(ranks) else None
        rows.append(row)
    return sorted(rows, key=lambda r: -r["rules_using_it"])


def error_analysis(df_eval, y, pred, fpr=0.01, columns=("ProductCD", "DeviceType", "card6")):
    """Recall and false positive rate per segment at one global threshold (1% FPR overall)."""
    y = np.asarray(y)
    flagged = np.asarray(pred) > np.quantile(np.asarray(pred)[y == 0], 1 - fpr)
    out = []
    for col in columns:
        if col not in df_eval.columns:
            continue
        values = df_eval[col].astype("object").fillna("none").astype(str).to_numpy()
        for value in sorted(set(values)):
            m = values == value
            fraud, legit = m & (y == 1), m & (y == 0)
            if m.sum() < 30:
                continue
            out.append({
                "attribute": col, "segment": value, "transactions": int(m.sum()), "fraud": int(fraud.sum()),
                "recall": float(flagged[fraud].mean()) if fraud.any() else None,
                "false_positive_rate": float(flagged[legit].mean()) if legit.any() else None,
            })
    overall = {"flagged": int(flagged.sum()), "caught_fraud": int((flagged & (y == 1)).sum()),
               "missed_fraud": int((~flagged & (y == 1)).sum()), "false_alarms": int((flagged & (y == 0)).sum())}
    return out, overall


CASE_FIELDS = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"]
CONTEXT_FEATURES = {
    "uk_prior_cnt": "Earlier transactions on this user key",
    "uk_cnt_1d": "Transactions on this user key in the past day",
    "uk_known_fraud_cnt": "Known fraud labels on this user key",
    "g_device_degree": "Earlier transactions on this device",
    "g_cards_per_device": "Distinct cards seen on this device",
    "g_email_degree": "Earlier transactions on this email domain",
}


def explain_cases(booster, x, cols, df_eval, feats_eval, y, pred, rules, per_kind=8, fpr=0.01):
    """Example transactions with their score, strongest SHAP contributions and matching rules."""
    y, pred = np.asarray(y), np.asarray(pred, dtype=np.float64)
    threshold = np.quantile(pred[y == 0], 1 - fpr)
    order = np.argsort(-pred)
    kinds = {
        "Caught fraud": [i for i in order if y[i] == 1 and pred[i] > threshold][:per_kind],
        "False alarm": [i for i in order if y[i] == 0 and pred[i] > threshold][:per_kind],
        "Missed fraud": [i for i in order[::-1] if y[i] == 1 and pred[i] <= threshold][:per_kind],
    }
    picked = [i for rows in kinds.values() for i in rows]
    if not picked:
        return []
    contrib = booster.predict(x[picked], pred_contrib=True)
    items = build_items(df_eval.iloc[picked])
    rank = stats.rankdata(pred) / len(pred)
    rule_sets = [(set(a.split(" & ")), a, lift, conf) for a, lift, conf in
                 zip(rules["antecedent"], rules["lift"], rules["confidence"])]
    cases, k = [], 0
    for kind, rows in kinds.items():
        for i in rows:
            row, c = df_eval.iloc[i], contrib[k]
            top = np.argsort(-np.abs(c[:-1]))[:6]
            have = set(items.iloc[k])
            matched = sorted((r for r in rule_sets if r[0] <= have), key=lambda r: -r[2])[:3]
            fields = {}
            for f in CASE_FIELDS:
                if f in row.index:
                    v = row[f]
                    fields[f] = None if pd.isna(v) else (round(float(v), 2) if f == "TransactionAmt" else str(v))
            context = {label: float(feats_eval.iloc[i][f]) for f, label in CONTEXT_FEATURES.items()
                       if f in feats_eval.columns and not pd.isna(feats_eval.iloc[i][f])}
            cases.append({
                "kind": kind, "transaction_id": int(row["TransactionID"]), "is_fraud": int(y[i]),
                "score": float(pred[i]), "score_percentile": float(rank[i]),
                "day": int(row["TransactionDT"] // 86400), "hour": int((row["TransactionDT"] // 3600) % 24),
                "fields": fields, "context": context,
                "contributions": [{"feature": cols[j], "value": None if np.isnan(x[i][j]) else float(x[i][j]),
                                   "shap": float(c[j])} for j in top],
                "matched_rules": [{"rule": a, "lift": float(lift), "confidence": float(conf)}
                                  for _, a, lift, conf in matched],
            })
            k += 1
    return cases
