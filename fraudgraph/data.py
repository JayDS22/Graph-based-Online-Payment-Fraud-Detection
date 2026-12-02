"""Loading and joining the IEEE-CIS tables."""
import os

import numpy as np
import pandas as pd

SYNTHETIC_MARKER = "SYNTHETIC_DATA.txt"     # written by tests/make_synthetic.py next to generated files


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


def _read_transactions(path, dtypes, sample_frac, seed):
    if sample_frac >= 1.0:
        tx = pd.read_csv(path, dtype=dtypes)
        return tx, len(tx)
    parts, total = [], 0
    for chunk in pd.read_csv(path, dtype=dtypes, chunksize=100_000):
        total += len(chunk)
        parts.append(chunk[keep_cards(chunk["card1"], sample_frac, seed)])
    return pd.concat(parts, ignore_index=True), total


def _read_identity(path, dtypes, keep_ids, sampled):
    idn = pd.read_csv(path)
    idn.columns = [c.replace("-", "_") for c in idn.columns]      # Kaggle's test file writes id-01
    rows = len(idn)
    if sampled:
        idn = idn[idn["TransactionID"].isin(keep_ids)].reset_index(drop=True)
    for c, dt in dtypes.items():
        if c in idn.columns:
            idn[c] = idn[c].astype(dt)
    return idn, rows


def load_raw(data_dir, sample_frac=1.0, seed=42, with_kaggle_test=False):
    """Return the joined table sorted by time, plus facts about the raw files.

    With `with_kaggle_test`, the unlabeled Kaggle test file is appended with
    isFraud = -1, so features for it are built with the same code path.
    """
    dtypes = _float32_columns()
    sampled = sample_frac < 1.0
    tx, total = _read_transactions(os.path.join(data_dir, "train_transaction.csv"), dtypes, sample_frac, seed)
    idn, identity_rows = _read_identity(os.path.join(data_dir, "train_identity.csv"), dtypes,
                                        tx["TransactionID"], sampled)
    shapes = {
        "transaction_rows": int(total), "transaction_cols": int(tx.shape[1]),
        "identity_rows": int(identity_rows), "identity_cols": int(idn.shape[1]),
        "sample_frac": float(sample_frac), "rows_used": int(len(tx)),
        "synthetic": os.path.exists(os.path.join(data_dir, SYNTHETIC_MARKER)),
    }

    if with_kaggle_test:
        test, test_total = _read_transactions(os.path.join(data_dir, "test_transaction.csv"), dtypes,
                                              sample_frac, seed)
        test_idn, _ = _read_identity(os.path.join(data_dir, "test_identity.csv"), dtypes,
                                     test["TransactionID"], sampled)
        test["isFraud"] = -1
        tx = pd.concat([tx, test], ignore_index=True)
        idn = pd.concat([idn, test_idn], ignore_index=True)
        shapes.update(kaggle_test_rows=int(test_total), kaggle_test_rows_used=int(len(test)))

    idn = idn.assign(has_identity=np.float32(1.0))
    df = tx.merge(idn, on="TransactionID", how="left")
    df["has_identity"] = df["has_identity"].fillna(0.0).astype("float32")
    df["isFraud"] = df["isFraud"].astype("int8")
    # Everything downstream assumes rows are in time order.
    df = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)

    wide = [c for c in df.columns if df[c].dtype == np.float64 and c != "TransactionAmt"]
    if wide:
        df[wide] = df[wide].astype("float32")
    return df, shapes
