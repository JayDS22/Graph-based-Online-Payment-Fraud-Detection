"""Checks that no feature, label statistic or sampled neighbor reads the future.

Each vectorised routine is compared with a slow, obviously-correct loop on
synthetic data.

    python -m pytest tests -q        (or: python tests/test_no_future.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fraudgraph import features, graph  # noqa: E402
from fraudgraph.config import Config  # noqa: E402
from fraudgraph.split import TEST, TRAIN, VAL, temporal_split  # noqa: E402

DAY = 86400


def _toy(n=4000, n_keys=300, seed=1):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(DAY, 182 * DAY, n))
    t[rng.integers(1, n, 200)] = t[rng.integers(0, n - 1, 200)]      # force some tied timestamps
    t = np.sort(t)
    key = rng.integers(-1, n_keys, n)                                 # -1 means "no entity"
    amt = rng.gamma(2.0, 50.0, n)
    y = (rng.random(n) < 0.1).astype(np.int8)
    return t, key, amt, y


def test_split_is_by_time_and_gap_hides_labels():
    t, _, _, _ = _toy()
    cfg = Config()
    s = temporal_split(t, cfg)
    assert t[s.part == TRAIN].max() < t[s.part == VAL].min() <= t[s.part == VAL].max() < t[s.part == TEST].min()
    assert t[s.fit].max() < s.train_end - cfg.gap_days * DAY
    assert (s.label_limit <= t - cfg.gap_days * DAY).all()
    assert s.label_limit[s.part == VAL].max() <= s.train_end - cfg.gap_days * DAY
    assert s.label_limit[s.part == TEST].max() <= s.val_end - cfg.gap_days * DAY


def test_later_stages_never_fit_on_the_rows_they_score():
    t, _, _, _ = _toy()
    cfg = Config()
    gap = cfg.gap_days * DAY
    s = temporal_split(t, cfg, stage="test")
    assert (s.part[s.evaluate] == TEST).all() and not (s.fit & s.evaluate).any()
    assert t[s.fit].max() < s.val_end - gap and (s.part[s.fit] <= VAL).all()
    assert s.label_limit.max() < s.val_end - gap
    # Submission stage: unlabeled rows come later in time and are the only rows scored.
    labeled = t < np.quantile(t, 0.8)
    s = temporal_split(t, cfg, stage="submission", labeled=labeled)
    assert (s.evaluate == ~labeled).all() and (s.part[~labeled] == 3).all()
    assert not (s.fit & ~labeled).any()
    assert s.label_limit.max() < t[~labeled].min() - gap


def test_user_key_aggregates_match_brute_force():
    t, key, amt, _ = _toy()
    got = features.user_key_aggregates(key, t, amt)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(t), 400, replace=False):
        if key[i] < 0:
            assert np.isnan(got["uk_prior_cnt"].iat[i])
            continue
        past = (key == key[i]) & (t < t[i])
        assert got["uk_prior_cnt"].iat[i] == past.sum()
        for name, w in (("1h", 3600), ("1d", DAY), ("7d", 7 * DAY)):
            win = past & (t >= t[i] - w)
            assert got[f"uk_cnt_{name}"].iat[i] == win.sum()
            if win.any():
                assert np.isclose(got[f"uk_mean_amt_{name}"].iat[i], amt[win].mean(), rtol=1e-4)
        if past.any():
            assert got["uk_secs_since_prev"].iat[i] == t[i] - t[past].max()
            assert np.isclose(got["uk_amt_minus_prior_mean"].iat[i], amt[i] - amt[past].mean(), rtol=1e-3, atol=1e-2)
        else:
            assert np.isnan(got["uk_secs_since_prev"].iat[i])


def test_label_statistics_respect_the_delay():
    t, key, _, y = _toy()
    s = temporal_split(t, Config())
    cnt, fraud, rate = features.delayed_label_stats(key, t, y, s.label_limit, prior=0.1, m=20.0)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(t), 400, replace=False):
        if key[i] < 0:
            assert np.isnan(cnt[i])
            continue
        known = (key == key[i]) & (t <= s.label_limit[i]) & (t < t[i])
        assert cnt[i] == known.sum() and fraud[i] == y[known].sum()
        assert np.isclose(rate[i], (y[known].sum() + 2.0) / (known.sum() + 20.0), rtol=1e-5)
    # Flipping a row's own label, or any later label, must not change its statistics.
    y2 = y.copy()
    y2[len(y) // 2:] = 1 - y2[len(y) // 2:]
    cnt2, fraud2, _ = features.delayed_label_stats(key, t, y2, s.label_limit, prior=0.1)
    half = len(y) // 2
    assert np.array_equal(np.nan_to_num(fraud[:half], nan=-1), np.nan_to_num(fraud2[:half], nan=-1))


def test_graph_features_match_brute_force():
    t, key, _, _ = _toy(n=1500, n_keys=120)
    rng = np.random.default_rng(3)
    other = rng.integers(-1, 60, len(t))
    deg = graph.past_degree(key, t)
    cards = graph.past_cards_per_device(other, key)
    comp = graph.past_component_size({"card": key, "email": other}, ["card", "email"])
    for i in rng.choice(len(t), 200, replace=False):
        if key[i] >= 0:
            assert deg[i] == ((key == key[i]) & (t < t[i])).sum()
        if other[i] >= 0:
            before = (other[:i] == other[i]) & (key[:i] >= 0)
            assert cards[i] == len(set(key[:i][before]))
    # Component size by brute force: flood fill over earlier rows only.
    for i in rng.choice(len(t), 40, replace=False):
        if key[i] < 0 and other[i] < 0:
            assert np.isnan(comp[i])
            continue
        seen_k = {key[i]} - {-1}
        seen_o = {other[i]} - {-1}
        members = np.zeros(i, dtype=bool)
        while True:
            new = (np.isin(key[:i], list(seen_k)) | np.isin(other[:i], list(seen_o))) & ~members
            if not new.any():
                break
            members |= new
            seen_k |= set(key[:i][members]) - {-1}
            seen_o |= set(other[:i][members]) - {-1}
        assert comp[i] == members.sum()


def test_common_entities_are_removed():
    import pandas as pd
    t, key, _, _ = _toy()
    small = np.char.add("small", (key % 50).astype(str))
    df = pd.DataFrame({"P_emaildomain": np.where(np.arange(len(t)) % 2 == 0, "big.com", small)})
    cfg = Config(max_entity_degree=500)
    ents, removed = graph.build_entities(df, key, temporal_split(t, cfg), cfg)
    assert removed["email"]["entities_removed"] == 1
    assert (ents["email"][::2] == -1).all() and (ents["email"][1::2] >= 0).all()


def test_card_sample_keeps_whole_cards_and_is_deterministic():
    from fraudgraph.data import keep_cards
    rng = np.random.default_rng(4)
    card1 = rng.integers(1000, 18000, 50_000).astype(float)
    keep = keep_cards(card1, 0.25, seed=42)
    assert 0.20 < keep.mean() < 0.30
    assert np.array_equal(keep, keep_cards(card1, 0.25, seed=42))
    kept, dropped = set(card1[keep]), set(card1[~keep])
    assert not kept & dropped                      # a card is either fully in or fully out
    assert keep_cards(card1, 1.0, seed=42).all()


def test_sampled_neighbors_are_strictly_earlier():
    try:
        from fraudgraph import gnn
    except ImportError:
        print("  (torch not installed, sampler test skipped)")
        return
    t, key, _, y = _toy()
    s = temporal_split(t, Config())
    index = gnn.EntityIndex(key, t)
    rng = np.random.default_rng(0)
    rows = np.flatnonzero(key >= 0)[:1000]
    has, nb = index.sample(rows, 10, rng)
    assert (key[nb] == key[rows[has]][:, None]).all()
    assert (t[nb] < t[rows[has]][:, None]).all()
    assert (has == np.array([((key == key[r]) & (t < t[r])).any() for r in rows])).all()
    batch = gnn.make_batch(rows, [index], 10, rng, t, y, s.label_limit, use_labels=True)
    target = rows[batch["slot_target"][batch["nb_slot"]]]
    shown = batch["nb_label"].sum(axis=1) > 0
    assert (t[batch["nb_rows"]][shown] <= s.label_limit[target][shown]).all()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
