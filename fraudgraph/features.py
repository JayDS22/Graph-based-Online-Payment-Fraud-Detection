"""Preprocessing and feature engineering.

Rule for this whole file: a feature for a transaction may read only rows that
are strictly earlier in time. Label-based features additionally respect the
label-delay limit from split.py.
"""
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

DAY = 86400
BIG = np.int64(1) << 26          # larger than any TransactionDT (about 1.6e7 seconds)
NOT_FEATURES = {"TransactionID", "isFraud", "TransactionDT"}
ID_LIKE = ["card1", "card2", "card3", "card5", "addr1", "addr2"]
TARGET_ENCODED = ["card1", "card2", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo"]


class KeyTimeline:
    """Rows grouped by an entity key and ordered by time inside each group.

    All lookups are vectorised with one sorted composite key (key, time), so the
    "strictly earlier rows of the same entity" are always a contiguous slice.
    """

    def __init__(self, key, t):
        key = np.asarray(key, dtype=np.int64)
        t = np.asarray(t, dtype=np.int64)
        n = len(key)
        self.valid = key >= 0
        self.order = np.lexsort((np.arange(n), t, key))
        self.k = key[self.order]
        self.t = t[self.order]
        self.comp = self.k * BIG + self.t
        self.inv = np.empty(n, dtype=np.int64)
        self.inv[self.order] = np.arange(n)
        self.gs = np.searchsorted(self.comp, self.k * BIG, side="left")   # start of the entity's block
        self.hi = np.searchsorted(self.comp, self.comp, side="left")      # rows [gs, hi) are strictly earlier

    def window_start(self, seconds):
        """First row of the same entity with time >= t - seconds."""
        return np.searchsorted(self.comp, self.k * BIG + np.maximum(self.t - seconds, 0), side="left")

    def up_to(self, limit):
        """One past the last row of the same entity with time <= limit (never the row itself)."""
        lim = np.asarray(limit, dtype=np.int64)[self.order]
        idx = np.searchsorted(self.comp, self.k * BIG + np.maximum(lim, 0), side="right")
        idx = np.where(lim >= 0, idx, self.gs)
        return np.minimum(idx, self.hi)

    def unsort(self, values):
        out = np.asarray(values, dtype=np.float64)[self.inv]
        out[~self.valid] = np.nan
        return out.astype(np.float32)


def codes_of(series):
    """Integer codes for any column; missing values become -1."""
    return pd.factorize(series, use_na_sentinel=True)[0].astype(np.int64)


def build_user_key(df):
    """Approximate customer key: card1 + addr1 + estimated card start day (day - D1)."""
    day = np.floor(df["TransactionDT"].to_numpy(np.float64) / DAY)
    card1 = df["card1"].to_numpy(np.float64)
    addr1 = df["addr1"].to_numpy(np.float64)
    d1 = df["D1"].to_numpy(np.float64)
    ok = ~np.isnan(card1) & ~np.isnan(d1)
    trio = np.stack([
        np.where(np.isnan(card1), -1, card1),
        np.where(np.isnan(addr1), -1, addr1),
        np.where(ok, day - d1, 0),
    ], axis=1).astype(np.int64)
    _, codes = np.unique(trio, axis=0, return_inverse=True)
    codes = np.asarray(codes, dtype=np.int64).ravel()
    codes[~ok] = -1
    return codes


def user_key_aggregates(key, t, amt):
    """Velocity and amount features per user key, from strictly earlier transactions."""
    tl = KeyTimeline(key, t)
    a = np.asarray(amt, dtype=np.float64)[tl.order]
    cs = np.concatenate([[0.0], np.cumsum(a)])
    out = {}
    for name, w in (("1h", 3600), ("1d", DAY), ("7d", 7 * DAY)):
        lo = tl.window_start(w)
        cnt = (tl.hi - lo).astype(np.float64)
        total = cs[tl.hi] - cs[lo]
        out[f"uk_cnt_{name}"] = tl.unsort(cnt)
        out[f"uk_mean_amt_{name}"] = tl.unsort(np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan))
    prior = (tl.hi - tl.gs).astype(np.float64)
    prior_mean = np.where(prior > 0, (cs[tl.hi] - cs[tl.gs]) / np.maximum(prior, 1), np.nan)
    prev_t = tl.t[np.maximum(tl.hi - 1, 0)]
    out["uk_prior_cnt"] = tl.unsort(prior)
    out["uk_secs_since_prev"] = tl.unsort(np.where(prior > 0, tl.t - prev_t, np.nan))
    out["uk_amt_minus_prior_mean"] = tl.unsort(a - prior_mean)
    out["uk_amt_ratio_prior_mean"] = tl.unsort(a / prior_mean)
    return pd.DataFrame(out)


def delayed_label_stats(key, t, y, label_limit, prior, m=20.0):
    """Fraud history of an entity using only labels that were already known.

    Returns (known label count, known fraud count, smoothed fraud rate).
    """
    tl = KeyTimeline(key, t)
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(y, dtype=np.float64)[tl.order])])
    idx = tl.up_to(label_limit)
    cnt = (idx - tl.gs).astype(np.float64)
    fraud = cs[idx] - cs[tl.gs]
    rate = (fraud + m * prior) / (cnt + m)
    return tl.unsort(cnt), tl.unsort(fraud), tl.unsort(rate)


def drop_sparse(df, cols, y, fit, max_missing, keep_corr):
    """Drop very sparse columns unless the missingness itself carries signal."""
    dropped = []
    yf = y[fit].astype(np.float64)
    for c in cols:
        miss = df[c].isna().to_numpy()[fit]
        rate = miss.mean()
        if rate <= max_missing:
            continue
        if miss.std() == 0 or abs(np.corrcoef(miss.astype(np.float64), yf)[0, 1]) < keep_corr:
            dropped.append(c)
    return dropped


def reduce_correlated(df, cols, fit, threshold, sample, seed):
    """Group columns by |correlation| and keep one representative per group.

    The representative is the column with the fewest missing values.
    Returns (kept columns, mapping dropped column -> representative).
    """
    if len(cols) < 2:
        return list(cols), {}
    rows = np.flatnonzero(fit)
    if len(rows) > sample:
        rows = np.random.default_rng(seed).choice(rows, sample, replace=False)
    x = df[cols].to_numpy(np.float64)[rows]
    miss = np.isnan(x).mean(axis=0)
    med = np.where(miss < 1, np.nanmedian(np.where(miss < 1, x, 0.0), axis=0), 0.0)
    x = np.where(np.isnan(x), med, x)
    sd = x.std(axis=0)
    corr = np.zeros((len(cols), len(cols)))
    live = sd > 0
    if live.sum() > 1:
        corr[np.ix_(live, live)] = np.abs(np.corrcoef(x[:, live], rowvar=False))
    kept, mapping = [], {}
    for j in np.argsort(miss, kind="stable"):
        match = next((k for k in kept if corr[j, k] > threshold), None)
        if match is None:
            kept.append(j)
        else:
            mapping[cols[j]] = cols[match]
    return [cols[j] for j in sorted(kept)], mapping


def build_features(df, split, cfg, log=print):
    """Return (feature table, column groups, user key codes, preprocessing notes)."""
    y = np.maximum(df["isFraud"].to_numpy(np.int8), 0)     # unlabeled rows (-1) never fall inside a label limit
    t = df["TransactionDT"].to_numpy(np.int64)
    fit, train = split.fit, split.history
    prior = float(y[fit].mean())
    notes = {}

    num_cols = [c for c in df.columns if c not in NOT_FEATURES and is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in NOT_FEATURES and not is_numeric_dtype(df[c])]

    sparse = drop_sparse(df, num_cols, y, fit, cfg.max_missing, cfg.keep_missing_corr)
    num_cols = [c for c in num_cols if c not in set(sparse)]
    notes["dropped_sparse"] = len(sparse)

    v_cols = [c for c in num_cols if c[0] == "V" and c[1:].isdigit()]
    v_kept, v_map = reduce_correlated(df, v_cols, fit, cfg.corr_threshold, cfg.corr_sample, cfg.seed)
    num_cols = [c for c in num_cols if c not in v_map]
    notes["v_columns_before"] = len(v_cols)
    notes["v_columns_after"] = len(v_kept)
    log(f"  dropped {len(sparse)} sparse columns; V columns {len(v_cols)} -> {len(v_kept)}")

    blocks = [df[num_cols].astype("float32")]
    base = list(num_cols)

    # Categoricals: integer codes when the cardinality is small, frequency encoding otherwise.
    extra = {}
    for c in cat_cols:
        if df[c].nunique(dropna=True) <= 30:
            code = codes_of(df[c]).astype(np.float32)
            code[code < 0] = np.nan
            extra[f"{c}_code"] = code
        else:
            extra[f"{c}_freq"] = None
    for c in ID_LIKE:
        if c in df.columns:
            extra[f"{c}_freq"] = None
    n_train = max(int(train.sum()), 1)
    for name in [k for k, v in extra.items() if v is None]:
        col = name[:-5]
        counts = df.loc[train, col].value_counts(dropna=True)
        extra[name] = (df[col].map(counts).fillna(0).to_numpy(np.float64) / n_train).astype(np.float32)
    dt = t
    amt = df["TransactionAmt"].to_numpy(np.float64)
    extra["hour"] = ((dt // 3600) % 24).astype(np.float32)
    extra["dow"] = ((dt // DAY) % 7).astype(np.float32)
    extra["amt_log"] = np.log1p(amt).astype(np.float32)
    extra["amt_cents"] = np.round((amt - np.floor(amt)) * 100).astype(np.float32)
    blocks.append(pd.DataFrame(extra, index=df.index))
    base += list(extra)

    # User-key aggregates (standard protocol only).
    user_key = build_user_key(df)
    uk = user_key_aggregates(user_key, t, amt)
    uk.index = df.index
    blocks.append(uk)

    # Label-based features (standard protocol only), all with the label delay applied.
    lab = {}
    cnt, fraud, rate = delayed_label_stats(user_key, t, y, split.label_limit, prior)
    lab["uk_known_label_cnt"], lab["uk_known_fraud_cnt"], lab["uk_known_fraud_rate"] = cnt, fraud, rate
    for c in TARGET_ENCODED:
        if c in df.columns:
            lab[f"te_{c}"] = delayed_label_stats(codes_of(df[c]), t, y, split.label_limit, prior)[2]
    lab = pd.DataFrame(lab, index=df.index)
    blocks.append(lab)

    feats = pd.concat(blocks, axis=1)
    groups = {"base": base, "userkey": list(uk.columns), "label": list(lab.columns)}
    notes["n_base"], notes["n_userkey"], notes["n_label"] = len(base), uk.shape[1], lab.shape[1]
    notes["user_keys"] = int(user_key.max() + 1)
    notes["rows_without_user_key"] = int((user_key < 0).sum())
    return feats, groups, user_key, notes


def protocol_columns(groups, protocol, graph=None):
    """Feature list for a protocol. `graph` is an optional list of graph feature columns."""
    cols = list(groups["base"])
    if protocol == "standard":
        cols += groups["userkey"] + groups["label"]
    elif protocol != "controlled":
        raise ValueError(protocol)
    if graph:
        cols += list(graph)
    return cols


def dense_matrix(feats, cols, fit):
    """Imputed, scaled matrix for models that cannot take missing values."""
    x = feats[cols].to_numpy(np.float32)
    x = np.sign(x) * np.log1p(np.abs(x))
    ref = x[fit]
    all_nan = np.isnan(ref).all(axis=0)
    med = np.where(all_nan, 0.0, np.nanmedian(np.where(all_nan, 0.0, ref), axis=0))
    x = np.where(np.isnan(x), med.astype(np.float32), x)
    mu, sd = x[fit].mean(axis=0), x[fit].std(axis=0)
    sd[sd == 0] = 1.0
    return np.clip((x - mu) / sd, -6, 6).astype(np.float32)
