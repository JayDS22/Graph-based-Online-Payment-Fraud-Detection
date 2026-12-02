"""Exploratory summary and the label-leakage audit."""
import numpy as np
import pandas as pd

from .features import codes_of

DAY = 86400


def eda_summary(df, shapes):
    y = df["isFraud"].to_numpy()
    t = df["TransactionDT"].to_numpy()
    miss = df.isna().mean()
    out = dict(shapes)
    out.update({
        "joined_rows": int(len(df)),
        "joined_cols": int(df.shape[1] - 1),            # minus the has_identity helper column
        "fraud_transactions": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "identity_coverage": float(df["has_identity"].mean()),
        "time_span_days": float((t.max() - t.min()) / DAY),
        "columns_over_50pct_missing": int((miss > 0.5).sum()),
        "columns_over_90pct_missing": int((miss > 0.9).sum()),
        "median_amount": float(df["TransactionAmt"].median()),
        "median_amount_fraud": float(df.loc[y == 1, "TransactionAmt"].median()),
    })
    if "ProductCD" in df.columns:
        by = df.groupby("ProductCD", observed=True)["isFraud"].agg(["size", "mean"])
        out["fraud_rate_by_product"] = {str(k): {"rows": int(v["size"]), "fraud_rate": float(v["mean"])}
                                        for k, v in by.iterrows()}
    out["fraud_rate_with_identity"] = float(y[df["has_identity"].to_numpy() == 1].mean())
    out["fraud_rate_without_identity"] = float(y[df["has_identity"].to_numpy() == 0].mean())
    return out


def _cluster_stats(key, y):
    """How strongly fraud labels cluster inside one grouping key (rows are time-ordered)."""
    s = pd.DataFrame({"k": key, "y": y.astype(np.float64)})
    s = s[s["k"] >= 0]
    prev = s.groupby("k")["y"].shift(1)
    g = s.groupby("k")["y"].agg(["sum", "count"])
    repeat = g[(g["count"] >= 2) & (g["sum"] > 0)]
    fraud_total = max(float(s["y"].sum()), 1.0)
    return {
        "groups": int(len(g)),
        "share_of_rows_with_an_earlier_row": float(prev.notna().mean()),
        "p_fraud_given_previous_fraud": float(s["y"][prev == 1].mean()) if (prev == 1).any() else None,
        "p_fraud_given_previous_legit": float(s["y"][prev == 0].mean()) if (prev == 0).any() else None,
        "fraud_rate_inside_groups_with_any_fraud": float(repeat["sum"].sum() / max(repeat["count"].sum(), 1)),
        "share_of_fraud_in_groups_with_2plus_fraud": float(g.loc[g["sum"] >= 2, "sum"].sum() / fraud_total),
    }


def leakage_audit(df, user_key):
    """Compare label clustering by user key and by card1 with the base rate.

    If labels were independent of the user, P(fraud | previous transaction of the
    same key was fraud) would be close to the base rate. A large gap is the
    footprint of the label propagation described by the data providers.
    """
    y = df["isFraud"].to_numpy()
    out = {"base_fraud_rate": float(y.mean()), "user_key": _cluster_stats(user_key, y)}
    if "card1" in df.columns:
        out["card1"] = _cluster_stats(codes_of(df["card1"]), y)
    return out


def to_markdown(eda, audit, split_summary):
    lines = ["# Exploratory summary", "",
             "| Item | Value |", "| --- | --- |",
             f"| Transaction table | {eda['transaction_rows']:,} rows x {eda['transaction_cols']} columns |",
             f"| Rows used in this run | {eda['rows_used']:,} ({eda['sample_frac']:.0%} of cards) |",
             f"| Identity table | {eda['identity_rows']:,} rows x {eda['identity_cols']} columns |",
             f"| Fraud transactions | {eda['fraud_transactions']:,} ({eda['fraud_rate']:.2%}) |",
             f"| Identity coverage | {eda['identity_coverage']:.1%} |",
             f"| Time span | {eda['time_span_days']:.0f} days |",
             f"| Columns over 50% missing | {eda['columns_over_50pct_missing']} |",
             f"| Columns over 90% missing | {eda['columns_over_90pct_missing']} |",
             f"| Fraud rate with / without identity data | {eda['fraud_rate_with_identity']:.2%} / "
             f"{eda['fraud_rate_without_identity']:.2%} |", "",
             "## Temporal split", "", "| Period | Rows | Fraud rate | Days |", "| --- | --- | --- | --- |"]
    for name, s in split_summary.items():
        lines.append(f"| {name} | {s['rows']:,} | {s['fraud_rate']:.2%} | {s['days']:.0f} |")
    lines += ["", "## Leakage audit", "",
              f"Base fraud rate: {audit['base_fraud_rate']:.2%}", "",
              "| Grouping | P(fraud given previous fraud) | P(fraud given previous legit) | "
              "Share of fraud in groups with 2+ fraud |", "| --- | --- | --- | --- |"]
    fmt = lambda v: "n/a" if v is None else f"{v:.2%}"
    for name in ("user_key", "card1"):
        if name in audit:
            a = audit[name]
            lines.append(f"| {name} | {fmt(a['p_fraud_given_previous_fraud'])} | "
                         f"{fmt(a['p_fraud_given_previous_legit'])} | "
                         f"{fmt(a['share_of_fraud_in_groups_with_2plus_fraud'])} |")
    return "\n".join(lines) + "\n"
