"""Loading and joining the two IEEE-CIS tables."""
import os

import numpy as np
import pandas as pd


def _float32_columns():
    cols = [f"V{i}" for i in range(1, 340)]
    cols += [f"C{i}" for i in range(1, 15)]
    cols += [f"D{i}" for i in range(1, 16)]
    cols += ["dist1", "dist2"] + [f"id_{i:02d}" for i in range(1, 12)]
    return {c: "float32" for c in cols}


def keep_cards(card1, frac, seed):
    """Deterministic sample of cards: every transaction of a kept card1 value stays together.

    Sampling whole cards (not rows) keeps each user's full history, so velocity
    features and card links mean the same thing as on the full data.
    """
    c = np.nan_to_num(np.asarray(card1, dtype=np.float64), nan=-1.0).astype(np.int64)
    return ((c + seed) * 2654435761) % (2 ** 32) < frac * 2 ** 32


def load_raw(data_dir, sample_frac=1.0, seed=42):
    """Return the joined table sorted by time, plus the raw table shapes."""
    dtypes = _float32_columns()
    path = os.path.join(data_dir, "train_transaction.csv")
    if sample_frac < 1.0:
        parts, total = [], 0
        for chunk in pd.read_csv(path, dtype=dtypes, chunksize=100_000):
            total += len(chunk)
            parts.append(chunk[keep_cards(chunk["card1"], sample_frac, seed)])
        tx = pd.concat(parts, ignore_index=True)
    else:
        tx = pd.read_csv(path, dtype=dtypes)
        total = len(tx)
    idn = pd.read_csv(os.path.join(data_dir, "train_identity.csv"))
    idn.columns = [c.replace("-", "_") for c in idn.columns]
    identity_rows = len(idn)
    if sample_frac < 1.0:
        idn = idn[idn["TransactionID"].isin(tx["TransactionID"])].reset_index(drop=True)
    for c, dt in dtypes.items():
        if c in idn.columns:
            idn[c] = idn[c].astype(dt)

    shapes = {
        "transaction_rows": int(total), "transaction_cols": int(tx.shape[1]),
        "identity_rows": int(identity_rows), "identity_cols": int(idn.shape[1]),
        "sample_frac": float(sample_frac), "rows_used": int(len(tx)),
    }

    idn = idn.assign(has_identity=np.float32(1.0))
    df = tx.merge(idn, on="TransactionID", how="left")
    df["has_identity"] = df["has_identity"].fillna(0.0).astype("float32")
    # Everything downstream assumes rows are in time order.
    df = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)

    wide = [c for c in df.columns if df[c].dtype == np.float64 and c != "TransactionAmt"]
    if wide:
        df[wide] = df[wide].astype("float32")
    return df, shapes
