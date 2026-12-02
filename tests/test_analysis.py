"""Statistics, attribution and the dashboard builder behave as specified."""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fraudgraph import analysis, dashboard  # noqa: E402


def _scores(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype(int)
    strong = y * 1.5 + rng.normal(0, 1, n)
    weak = y * 0.4 + rng.normal(0, 1, n)
    return y, strong, weak


def test_bootstrap_intervals_cover_the_estimate_and_rank_models():
    from sklearn.metrics import average_precision_score
    y, strong, weak = _scores()
    out = analysis.bootstrap(y, {"strong": strong, "weak": weak}, [("strong", "weak"), ("weak", "strong")], 120, seed=1)
    for name, pred in (("strong", strong), ("weak", weak)):
        lo, hi = out["models"][name]["pr_auc_ci"]
        assert lo < average_precision_score(y, pred) < hi
    better, worse = out["pairs"]
    assert better["ci"][0] > 0 and better["share_of_resamples_where_a_wins"] == 1.0
    assert worse["ci"][1] < 0 and np.isclose(better["pr_auc_difference"], -worse["pr_auc_difference"])


def test_mcnemar_counts_discordant_decisions():
    y, strong, weak = _scores()
    same = analysis.mcnemar(y, strong, strong)
    assert same["only_a_correct"] == same["only_b_correct"] == 0 and same["p_value"] == 1.0
    diff = analysis.mcnemar(y, strong, weak)
    assert diff["only_a_correct"] > diff["only_b_correct"] and diff["p_value"] < 0.01
    # Decisions are taken at each model's own 1% false positive threshold.
    flagged = strong > np.quantile(strong[y == 0], 0.99)
    assert abs(flagged[y == 0].mean() - 0.01) < 2e-3


def test_feature_groups_and_error_segments():
    groups = {"base": ["TransactionAmt"], "userkey": ["uk_cnt_1d"], "label": ["te_card1"]}
    assert analysis.feature_group("uk_cnt_1d", groups) == "userkey"
    assert analysis.feature_group("te_card1", groups) == "label"
    assert analysis.feature_group("g_device_fraud_rate", groups) == "label"
    assert analysis.feature_group("g_device_degree", groups) == "graph"
    assert analysis.feature_group("TransactionAmt", groups) == "base"
    y, strong, _ = _scores()
    df = pd.DataFrame({"ProductCD": np.where(np.arange(len(y)) % 2 == 0, "W", "C")})
    segments, overall = analysis.error_analysis(df, y, strong, columns=("ProductCD",))
    assert overall["caught_fraud"] + overall["missed_fraud"] == y.sum()
    assert overall["false_alarms"] + overall["caught_fraud"] == overall["flagged"]
    assert sum(s["transactions"] for s in segments) == len(y)
    assert sum(s["fraud"] for s in segments) == y.sum()


def test_rule_attributes_map_to_shap_ranks():
    rules = pd.DataFrame({"antecedent": ["amt<25 & product=C", "product=C & device=mobile", "hour 0-5"]})
    shap = pd.DataFrame({"feature": ["ProductCD_code", "amt_log", "hour", "C1"], "rank": [1, 2, 3, 4]})
    rows = {r["attribute"]: r for r in analysis.rules_vs_shap(rules, {"standard": shap})}
    assert rows["product"]["rules_using_it"] == 2 and rows["product"]["best_shap_rank_standard"] == 1
    assert rows["amount"]["rules_using_it"] == 1 and rows["amount"]["best_shap_rank_standard"] == 2
    assert rows["device"]["best_shap_rank_standard"] is None


def test_dashboard_is_self_contained_and_labels_synthetic_runs():
    summary = {"generated": "2026-01-01", "preset": "fast", "config": {"gap_days": 30, "sensitivity_gap_days": 60},
               "eda": {"synthetic": True, "sample_frac": 1.0, "rows_used": 10, "transaction_rows": 10, "joined_rows": 10,
                       "fraud_rate": 0.1, "fraud_transactions": 1, "identity_coverage": 0.2},
               "leakage_audit": {"user_key": {"p_fraud_given_previous_fraud": 0.5, "p_fraud_given_previous_legit": 0.01}},
               "preprocessing": {"user_keys": 3, "dropped_sparse": 0, "v_columns_before": 2, "v_columns_after": 1},
               "rules": {"top": [], "rules_kept": 0}, "clusters": {"clusters": 0}, "graph": {}, "split": {},
               "results": [], "final_evaluation": False, "runtime_minutes": 0.1, "peak_memory_gb": 0.1,
               "tuned": {"secret": "</script><script>alert(1)</script>"}}
    with tempfile.TemporaryDirectory() as tmp:
        path = dashboard.build(summary, os.path.join(tmp, "dashboard.html"))
        page = open(path, encoding="utf-8").read()
    assert page.startswith("<!DOCTYPE html>") and "Graph Fraud Detection Demo" in page
    assert "__DATA__" not in page and "__TITLE__" not in page
    assert "http://" not in page.replace("http://www.w3.org/2000/svg", "") and "https://" not in page
    assert "alert(1)" not in page                                  # fields the page does not use are left out
    start = page.index("const S = ") + len("const S = ")
    data = json.loads(page[start:page.index(";\n", start)])
    assert data["eda"]["synthetic"] is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
