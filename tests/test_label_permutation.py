"""End-to-end leak check: with shuffled labels nothing should be predictable.

If any feature, graph statistic or sampled neighbor could see a row's own label
(or a label from its future), a model would still score well after the labels
are shuffled. Here every model must fall back to roughly the base rate.

    python tests/test_label_permutation.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from fraudgraph import data, features, graph, models  # noqa: E402
from fraudgraph.config import Config  # noqa: E402
from fraudgraph.split import VAL, temporal_split  # noqa: E402
from make_synthetic import generate  # noqa: E402


def _scores(shuffle, n_rows=12_000):
    cfg = Config(optuna_trials=1, max_boost_rounds=200, early_stopping=30, gnn_epochs=2)
    tx, idn = generate(n_rows, seed=5)
    if shuffle:
        tx["isFraud"] = np.random.default_rng(0).permutation(tx["isFraud"].to_numpy())
    with tempfile.TemporaryDirectory() as tmp:
        tx.to_csv(os.path.join(tmp, "train_transaction.csv"), index=False)
        idn.to_csv(os.path.join(tmp, "train_identity.csv"), index=False)
        df, _ = data.load_raw(tmp)
    y = df["isFraud"].to_numpy(np.int8)
    t = df["TransactionDT"].to_numpy(np.int64)
    split = temporal_split(t, cfg)
    fit, val = split.fit, split.part == VAL
    feats, groups, user_key, _ = features.build_features(df, split, cfg, log=lambda *_: None)
    entities, _ = graph.build_entities(df, user_key, split, cfg)
    gfeats, gcols = graph.build_graph_features(entities, t, y, split, float(y[fit].mean()))
    gfeats.index = feats.index
    feats = pd.concat([feats, gfeats], axis=1)

    cols = features.protocol_columns(groups, "standard", gcols[("standard", True)])
    x = feats[cols].to_numpy(np.float32)
    params = {"learning_rate": 0.1, "num_leaves": 31}
    out = {"base_rate": float(y[val].mean())}
    pred, _ = models.fit_lgbm(x[fit], y[fit], x[val], y[val], params, cfg)
    out["lightgbm_with_graph"] = float(average_precision_score(y[val], pred))
    try:
        from fraudgraph import gnn
        dense = features.dense_matrix(feats, features.protocol_columns(groups, "standard"), fit)
        pred, _ = gnn.train_graphsage(dense, y, t, entities, ["card", "email", "device"],
                                      np.flatnonzero(fit), np.flatnonzero(val), split.label_limit,
                                      use_labels=True, cfg=cfg, log=lambda *_: None)
        out["graphsage"] = float(average_precision_score(y[val], pred))
    except ImportError:
        pass
    return out


def leak_check():
    """Validation PR AUC with real labels and with shuffled labels."""
    return _scores(shuffle=False), _scores(shuffle=True)


def assert_no_leak(real, shuffled):
    for name in ("lightgbm_with_graph", "graphsage"):
        if name in real:
            assert real[name] > 3 * real["base_rate"], f"{name} learned nothing on real labels"
            assert shuffled[name] < 3 * shuffled["base_rate"], f"{name} predicts shuffled labels: leak"


def test_shuffled_labels_are_not_predictable():
    real, shuffled = leak_check()
    print("  real labels:    ", {k: round(v, 3) for k, v in real.items()})
    print("  shuffled labels:", {k: round(v, 3) for k, v in shuffled.items()})
    assert_no_leak(real, shuffled)


if __name__ == "__main__":
    test_shuffled_labels_are_not_predictable()
    print("ok  test_shuffled_labels_are_not_predictable")
