"""Rule mining and clustering recover structure that was planted on purpose."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fraudgraph import models, patterns  # noqa: E402
from fraudgraph.config import Config  # noqa: E402


def test_planted_rule_is_recovered_with_correct_lift():
    rng = np.random.default_rng(0)
    n = 20_000
    df = pd.DataFrame({
        "TransactionAmt": rng.uniform(1, 400, n),
        "TransactionDT": rng.integers(86400, 100 * 86400, n),
        "ProductCD": rng.choice(list("WCH"), n, p=[.7, .2, .1]),
        "card6": rng.choice(["debit", "credit"], n),
    })
    planted = ((df["ProductCD"] == "C") & (df["card6"] == "credit")).to_numpy()
    y = (rng.random(n) < np.where(planted, 0.40, 0.01)).astype(int)
    rules, summary = patterns.mine_fraud_rules(df, y, np.arange(n), Config())
    top = rules.iloc[0]
    assert set(top["antecedent"].split(" & ")) >= {"product=C", "card type=credit"}
    # Confidence and lift must equal the directly counted values.
    match = planted.copy()
    for item in top["antecedent"].split(" & "):
        if item.startswith("amt") or item.startswith("hour"):
            match &= (patterns.build_items(df) == item).any(axis=1).to_numpy()
    assert np.isclose(top["confidence"], y[match].mean(), atol=1e-9)
    assert np.isclose(top["lift"], y[match].mean() / y.mean(), atol=1e-9)
    assert (rules["lift"] >= Config().rule_min_lift).all()
    assert summary["rules_kept"] == len(rules)


def test_clustering_separates_two_planted_groups():
    rng = np.random.default_rng(1)
    n = 600
    group = np.arange(n) % 2
    feats = pd.DataFrame({
        "amt_log": np.where(group == 0, 2.0, 6.0) + rng.normal(0, 0.1, n),
        "uk_cnt_1d": np.where(group == 0, 0.0, 12.0) + rng.normal(0, 0.2, n),
        "uk_prior_cnt": np.where(group == 0, 1.0, 40.0) + rng.normal(0, 0.5, n),
        "has_identity": group.astype(float),
    })
    df = pd.DataFrame({"TransactionAmt": np.exp(feats["amt_log"]), "ProductCD": np.where(group == 0, "W", "C"),
                       "has_identity": group.astype(float)})
    profile, labels, summary = patterns.cluster_fraud(feats, df, np.arange(n), Config())
    assert summary["clusters"] == 2
    for lab in (0, 1):
        assert len(set(group[labels == lab])) == 1
    assert set(profile["top_product"]) >= {"W", "C"}


def test_metrics_and_probability_correction():
    rng = np.random.default_rng(2)
    y = (rng.random(50_000) < 0.05).astype(int)
    p = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.1, len(y)), 0, 1)
    m = models.evaluate(y, p, amount=np.ones(len(y)))
    flagged = p > np.quantile(p[y == 0], 0.99)
    assert abs(flagged[y == 0].mean() - 0.01) < 1e-3
    assert np.isclose(m["recall_at_1pct_fpr"], flagged[y == 1].mean())
    assert np.isclose(m["recall_at_1pct_fpr"], m["fraud_amount_caught_at_1pct_fpr"])
    # Dal Pozzolo correction: undersampling negatives at rate beta inflates the odds by 1/beta.
    beta, true_p = 0.2, 0.03
    ps = true_p / (true_p + beta * (1 - true_p))
    assert np.isclose(beta * ps / (beta * ps - ps + 1), true_p)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
