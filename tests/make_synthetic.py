"""Generate SYNTHETIC data with the IEEE-CIS column layout, for testing the code only.

The numbers a pipeline produces on this data mean nothing about real fraud and
must never be reported as results. The generator exists so that every stage can
be run and unit-tested without the Kaggle files.

    python tests/make_synthetic.py --out /tmp/synthetic_ieee --rows 30000
    python tests/make_synthetic.py --out /tmp/synthetic_ieee --with-test    # also writes Kaggle-style test files
"""
import argparse
import os

import numpy as np
import pandas as pd

DAY = 86400
SPAN_DAYS = 182


def generate(n_rows=30_000, seed=0, span_days=SPAN_DAYS):
    rng = np.random.default_rng(seed)
    n_users = max(n_rows // 6, 50)

    # ---- users
    card1_pool = rng.choice(np.arange(1000, 18000), 300, replace=False)
    u_card1 = rng.choice(card1_pool, n_users, p=_zipf(300, 0.8, rng))
    u_card2 = (u_card1 * 7 % 500 + 100).astype(float)
    u_card3 = np.where(rng.random(n_users) < 0.88, 150.0, 185.0)
    u_card4 = rng.choice(["visa", "mastercard", "american express", "discover"], n_users, p=[.65, .30, .03, .02])
    u_card5 = rng.choice([226.0, 224.0, 166.0, 102.0, 117.0], n_users)
    u_card6 = rng.choice(["debit", "credit"], n_users, p=[.75, .25])
    u_addr1 = rng.choice(np.arange(100, 540, 7), n_users).astype(float)
    u_addr1[rng.random(n_users) < 0.1] = np.nan
    u_start = rng.integers(-300, 150, n_users)
    big = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com"]
    small = [f"mail{i}.com" for i in range(15)]
    u_email = rng.choice(big + small, n_users, p=[.40, .17, .08, .06, .05] + [.24 / 15] * 15).astype(object)
    u_email[rng.random(n_users) < 0.16] = np.nan
    u_has_id = rng.random(n_users) < 0.25
    generic = ["Windows", "iOS Device", "MacOS"]
    u_device = np.where(rng.random(n_users) < 0.55, rng.choice(generic, n_users),
                        np.array([f"SM-{rng.integers(100, 400)}" for _ in range(n_users)], dtype=object))
    u_os = rng.choice(["Windows 10", "iOS 11.2", "Mac OS X 10_13", "Android 7.0"], n_users)
    u_browser = rng.choice(["chrome 63.0", "mobile safari 11.0", "ie 11.0", "firefox 57.0"], n_users)
    u_res = rng.choice(["1920x1080", "1366x768", "2208x1242", "1334x750"], n_users)

    # Fraud rings: a few devices shared by several stolen-card users.
    ring_users = rng.choice(np.flatnonzero(u_has_id), min(200, int(u_has_id.sum())), replace=False)
    ring_id = rng.integers(0, 30, len(ring_users))
    u_device[ring_users] = np.array([f"RING-{i}" for i in ring_id], dtype=object)
    u_res[ring_users] = "800x600"
    u_ring = np.zeros(n_users, dtype=bool)
    u_ring[ring_users] = True
    u_compromised_at = np.where(rng.random(n_users) < 0.04, rng.uniform(5, span_days, n_users), np.inf)

    # ---- transactions
    user = rng.choice(n_users, n_rows, p=_zipf(n_users, 0.5, rng))
    first_day = np.maximum(u_start[user], 0) + 1
    day = first_day + rng.random(n_rows) * (span_days - first_day)
    order = np.argsort(day, kind="stable")
    user, day = user[order], day[order]
    dt = (day * DAY).astype(np.int64)

    p_fraud = np.full(n_rows, 0.003)
    p_fraud[day >= u_compromised_at[user]] = 0.85
    p_fraud[u_ring[user]] = 0.70
    fraud = (rng.random(n_rows) < p_fraud).astype(int)

    product = rng.choice(list("WCHRS"), n_rows, p=[.74, .11, .06, .06, .03]).astype(object)
    product[(fraud == 1) & (rng.random(n_rows) < 0.5)] = "C"
    amount = np.round(np.exp(rng.normal(4.2, 0.9, n_rows)) * np.where(fraud == 1, 1.6, 1.0), 2)
    small = (fraud == 1) & (rng.random(n_rows) < 0.3)      # card-testing style small charges
    amount[small] = np.round(rng.uniform(5, 25, int(small.sum())), 0)

    tx = pd.DataFrame({
        "TransactionID": 2_987_000 + np.arange(n_rows),
        "isFraud": fraud,
        "TransactionDT": dt,
        "TransactionAmt": amount,
        "ProductCD": product,
        "card1": u_card1[user], "card2": u_card2[user], "card3": u_card3[user],
        "card4": u_card4[user], "card5": u_card5[user], "card6": u_card6[user],
        "addr1": u_addr1[user], "addr2": 87.0,
        "dist1": _with_nan(rng.gamma(1.2, 80, n_rows), 0.6, rng),
        "dist2": _with_nan(rng.gamma(1.2, 150, n_rows), 0.93, rng),
        "P_emaildomain": u_email[user],
        "R_emaildomain": np.where(rng.random(n_rows) < 0.75, np.nan, u_email[user]),
    })
    activity = np.bincount(user, minlength=n_users)[user]
    for i in range(1, 15):
        tx[f"C{i}"] = rng.poisson(0.2 + activity * rng.uniform(0.01, 0.3) + fraud * rng.uniform(0, 2)).astype(float)
    tx["D1"] = np.floor(day) - u_start[user]
    for i in range(2, 16):
        tx[f"D{i}"] = _with_nan(np.abs(tx["D1"].to_numpy() * rng.uniform(0.2, 1.0) + rng.normal(0, 20, n_rows)).round(),
                                rng.uniform(0.2, 0.9), rng)
    for i in range(1, 10):
        vals = ["M0", "M1", "M2"] if i == 4 else ["T", "F"]
        tx[f"M{i}"] = _with_nan(rng.choice(vals, n_rows).astype(object), rng.uniform(0.3, 0.6), rng)

    # V columns: noisy copies of a few latent factors, missing in blocks.
    latent = rng.normal(size=(n_rows, 12)) + fraud[:, None] * rng.uniform(0, 0.8, 12)
    v = {}
    blocks = [(1, 11, .30), (12, 34, .10), (35, 52, .25), (53, 74, .12), (75, 94, .15), (95, 137, .001),
              (138, 166, .86), (167, 216, .76), (217, 278, .77), (279, 321, .001), (322, 339, .95)]
    for lo, hi, rate in blocks:
        missing = rng.random(n_rows) < rate
        for j in range(lo, hi + 1):
            col = latent[:, rng.integers(0, 12)] * rng.uniform(0.5, 2) + rng.normal(0, rng.uniform(0.05, 1.0), n_rows)
            col = np.round(np.abs(col), 1 if j % 3 else 0)
            col[missing] = np.nan
            v[f"V{j}"] = col.astype(np.float32)
    tx = pd.concat([tx, pd.DataFrame(v)], axis=1)

    # ---- identity table (only for users with device data)
    rows = np.flatnonzero(u_has_id[user])
    uid = user[rows]
    idn = pd.DataFrame({"TransactionID": tx["TransactionID"].to_numpy()[rows]})
    for i in range(1, 12):
        idn[f"id_{i:02d}"] = _with_nan(rng.normal(0, 10, len(rows)).round(), rng.uniform(0, 0.6), rng)
    text_cols = {12: ["Found", "NotFound"], 15: ["Found", "New", "Unknown"], 16: ["Found", "NotFound"],
                 23: ["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS"], 27: ["Found"], 28: ["Found", "New"],
                 29: ["Found", "NotFound"], 34: ["match_status:1", "match_status:2"],
                 35: ["T", "F"], 36: ["T", "F"], 37: ["T", "F"], 38: ["T", "F"]}
    for i in range(12, 39):
        if i == 30:
            idn["id_30"] = u_os[uid]
        elif i == 31:
            idn["id_31"] = u_browser[uid]
        elif i == 33:
            idn["id_33"] = _with_nan(u_res[uid].astype(object), 0.3, rng)
        elif i in text_cols:
            idn[f"id_{i}"] = _with_nan(rng.choice(text_cols[i], len(rows)).astype(object),
                                       0.95 if i in (23, 27) else 0.1, rng)
        else:
            idn[f"id_{i}"] = _with_nan(rng.integers(100, 600, len(rows)).astype(float), rng.uniform(0.05, 0.9), rng)
    idn["DeviceType"] = np.where(np.isin(u_os[uid], ["iOS 11.2", "Android 7.0"]), "mobile", "desktop")
    idn["DeviceInfo"] = _with_nan(u_device[uid].astype(object), 0.15, rng)
    return tx, idn


def generate_with_test(n_rows=30_000, seed=0, gap_days=30, test_days=60):
    """Labeled files plus a Kaggle-style unlabeled test set that starts after a gap, as in the competition."""
    span = SPAN_DAYS + gap_days + test_days
    tx, idn = generate(int(n_rows * span / SPAN_DAYS), seed, span_days=span)
    day = tx["TransactionDT"] / DAY
    train = tx[day < SPAN_DAYS].reset_index(drop=True)
    test = tx[day >= SPAN_DAYS + gap_days].drop(columns="isFraud").reset_index(drop=True)
    train_idn = idn[idn["TransactionID"].isin(train["TransactionID"])].reset_index(drop=True)
    test_idn = idn[idn["TransactionID"].isin(test["TransactionID"])].reset_index(drop=True)
    test_idn.columns = [c.replace("id_", "id-") for c in test_idn.columns]      # as in Kaggle's test_identity.csv
    return train, train_idn, test, test_idn


def write(out, tx, idn, test=None, test_idn=None):
    os.makedirs(out, exist_ok=True)
    tx.to_csv(os.path.join(out, "train_transaction.csv"), index=False)
    idn.to_csv(os.path.join(out, "train_identity.csv"), index=False)
    if test is not None:
        test.to_csv(os.path.join(out, "test_transaction.csv"), index=False)
        test_idn.to_csv(os.path.join(out, "test_identity.csv"), index=False)
    with open(os.path.join(out, "SYNTHETIC_DATA.txt"), "w") as f:      # the pipeline labels every output when it sees this
        f.write("Synthetic data generated by tests/make_synthetic.py. Not the IEEE-CIS dataset.\n")


def _zipf(n, s, rng):
    w = 1.0 / np.arange(1, n + 1) ** s
    rng.shuffle(w)
    return w / w.sum()


def _with_nan(values, rate, rng):
    values = np.array(values, dtype=object if getattr(values, "dtype", None) == object else float)
    values[rng.random(len(values)) < rate] = np.nan
    return values


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/synthetic_ieee")
    ap.add_argument("--rows", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-test", action="store_true", help="also write Kaggle-style unlabeled test files")
    a = ap.parse_args()
    if a.with_test:
        tx, idn, test, test_idn = generate_with_test(a.rows, a.seed)
        write(a.out, tx, idn, test, test_idn)
    else:
        tx, idn = generate(a.rows, a.seed)
        write(a.out, tx, idn)
    print(f"SYNTHETIC test data written to {a.out}: {tx.shape} transactions, {idn.shape} identity rows, "
          f"fraud rate {tx['isFraud'].mean():.3f}")
