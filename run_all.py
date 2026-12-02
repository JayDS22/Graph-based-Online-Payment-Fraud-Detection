"""Run the project pipeline up to the validation comparison.

Covers proposal weeks 1 to 10 plus the comparison table:
data audit -> features -> split and protocols -> pattern discovery ->
tabular models -> graph features -> GraphSAGE -> results tables.

The test period is split off and never scored here. Test-set evaluation,
confidence intervals, the 60-day gap rerun and SHAP are the remaining work.

    python run_all.py --data-dir /kaggle/input/ieee-fraud-detection --preset standard
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from fraudgraph import data, eda, features, graph, models, patterns
from fraudgraph.config import PRESETS, Config
from fraudgraph.split import TRAIN, VAL, temporal_split

PROTOCOLS = ("standard", "controlled")
TABLE_ROWS = ["Logistic regression", "XGBoost", "LightGBM", "Isolation Forest",
              "LightGBM with graph features", "GraphSAGE"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=Config.data_dir)
    ap.add_argument("--out-dir", default=Config.out_dir)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="standard")
    ap.add_argument("--gap-days", type=int, default=Config.gap_days)
    ap.add_argument("--trials", type=int, default=None, help="override the Optuna trial count")
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="run on a deterministic sample of cards (e.g. 0.25) instead of the full data")
    ap.add_argument("--skip-gnn", action="store_true")
    ap.add_argument("--skip-imbalance", action="store_true")
    return ap.parse_args()


def peak_memory_gb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    except ImportError:          # not available on Windows
        return None


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main():
    args = parse_args()
    cfg = Config(data_dir=args.data_dir, out_dir=args.out_dir, gap_days=args.gap_days,
                 **PRESETS[args.preset])
    if args.trials is not None:
        cfg.optuna_trials = args.trials
    cfg.sample_frac = args.sample_frac
    if cfg.sample_frac < 1.0:      # "very common" is relative to the amount of data
        cfg.max_entity_degree = max(50, int(cfg.max_entity_degree * cfg.sample_frac))
    os.makedirs(cfg.out_dir, exist_ok=True)
    out = lambda name: os.path.join(cfg.out_dir, name)
    started = time.time()

    def log(msg):
        print(f"[{time.time() - started:6.0f}s] {msg}", flush=True)

    # ------------------------------------------------------------------ 1. data, split, features
    log("loading and joining the tables")
    df, shapes = data.load_raw(cfg.data_dir, cfg.sample_frac, cfg.seed)
    if cfg.sample_frac < 1.0:
        log(f"SAMPLE RUN: {cfg.sample_frac:.0%} of cards, {shapes['rows_used']:,} of "
            f"{shapes['transaction_rows']:,} transactions")
    y = df["isFraud"].to_numpy(np.int8)
    t = df["TransactionDT"].to_numpy(np.int64)
    amount = df["TransactionAmt"].to_numpy(np.float64)
    split = temporal_split(t, cfg)
    fit, val, train = split.fit, split.part == VAL, split.part == TRAIN
    fit_rows, val_rows = np.flatnonzero(fit), np.flatnonzero(val)
    y_fit, y_val, amount_val = y[fit], y[val], amount[val]
    prior = float(y_fit.mean())
    split_summary = split.summary(t, y)
    log(f"rows: {len(df):,}; labeled training rows: {len(fit_rows):,}; validation rows: {len(val_rows):,}")

    log("building features")
    feats, groups, user_key, prep_notes = features.build_features(df, split, cfg, log)

    eda_out = eda.eda_summary(df, shapes)
    audit = eda.leakage_audit(df, user_key)
    with open(out("eda_summary.md"), "w") as f:
        f.write(eda.to_markdown(eda_out, audit, split_summary))

    results, preds, tuned = [], {}, {}

    def record(model, protocol, pred, variant="", **extra):
        row = {"model": model, "protocol": protocol, "variant": variant}
        row.update(models.evaluate(y_val, pred, amount_val))
        row.update(extra)
        results.append(row)
        preds[f"{model}__{protocol}__{variant}".replace(" ", "_")] = np.asarray(pred, dtype=np.float32)
        log(f"  {model:<30} {protocol:<10} {variant:<16} PR AUC {row['pr_auc']:.4f}  ROC AUC {row['roc_auc']:.4f}")

    # ------------------------------------------------------------------ 2. pattern discovery
    log("mining class association rules (FP-Growth)")
    rules, rule_summary = patterns.mine_fraud_rules(df, y, fit_rows, cfg)
    rules.to_csv(out("fraud_rules.csv"), index=False)
    top_lift = rule_summary["highest_lift"]
    log(f"  {rule_summary['rules_kept']} rules kept" + (f", highest lift {top_lift:.2f}" if top_lift else ""))

    log("clustering fraud cases (HDBSCAN)")
    fraud_rows = fit_rows[y_fit == 1]
    cluster_profile, cluster_labels, cluster_summary = patterns.cluster_fraud(feats, df, fraud_rows, cfg)
    cluster_profile.to_csv(out("fraud_clusters.csv"), index=False)
    pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[fraud_rows],
                  "cluster": cluster_labels}).to_csv(out("fraud_cluster_assignments.csv"), index=False)
    log(f"  {cluster_summary['clusters']} clusters, {cluster_summary['noise_share']:.1%} noise")

    # ------------------------------------------------------------------ 3. tabular models
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    dense, imbalance = {}, []
    for protocol in PROTOCOLS:
        cols = features.protocol_columns(groups, protocol)
        log(f"tabular models, {protocol} protocol ({len(cols)} features)")
        x = feats[cols].to_numpy(np.float32)
        x_fit, x_val = x[fit], x[val]
        dense[protocol] = features.dense_matrix(feats, cols, fit)
        d = dense[protocol]

        pred, params = models.tune_logreg(d[fit], y_fit, d[val], y_val, cfg)
        record("Logistic regression", protocol, pred, n_features=len(cols), params=json.dumps(params))
        pred, params = models.tune_xgb(x_fit, y_fit, x_val, y_val, cfg, gpu)
        record("XGBoost", protocol, pred, n_features=len(cols), params=json.dumps(params))
        pred, params = models.tune_lgbm(x_fit, y_fit, x_val, y_val, cfg)
        tuned[protocol] = params
        record("LightGBM", protocol, pred, n_features=len(cols), params=json.dumps(params))
        pred, params = models.tune_iforest(d[train], d[val], y_val, cfg)
        record("Isolation Forest", protocol, pred, n_features=len(cols), params=json.dumps(params))

        if protocol == "standard" and not args.skip_imbalance:
            log("imbalance side experiment (LightGBM, standard protocol)")
            cat_idx = [i for i, c in enumerate(cols) if c.endswith("_code")]
            imbalance = models.imbalance_experiment(x_fit, y_fit, x_val, y_val, d[fit], d[val],
                                                    cat_idx, tuned[protocol], cfg)
            pd.DataFrame(imbalance).to_csv(out("imbalance_experiment.csv"), index=False)
        del x, x_fit, x_val

    # ------------------------------------------------------------------ 4. graph
    log("building the bipartite graph")
    entities, removed = graph.build_entities(df, user_key, split, cfg)
    gfeats, gcols = graph.build_graph_features(entities, t, y, split, prior)
    gfeats.index = feats.index
    feats = pd.concat([feats, gfeats], axis=1)
    stats = {}
    for protocol in PROTOCOLS:
        for devices in (True, False):
            name = f"{protocol}, {'with' if devices else 'without'} device nodes"
            stats[name] = graph.graph_stats(entities, graph.variant_types(protocol, devices))
            log(f"  graph [{name}]: {stats[name]['nodes']:,} nodes, {stats[name]['edges']:,} edges")

    for protocol in PROTOCOLS:
        for devices in (True, False):
            variant = "with devices" if devices else "without devices"
            cols = features.protocol_columns(groups, protocol, gcols[(protocol, devices)])
            x = feats[cols].to_numpy(np.float32)
            pred, rounds = models.fit_lgbm(x[fit], y_fit, x[val], y_val, tuned[protocol], cfg)
            record("LightGBM with graph features", protocol, pred, variant,
                   n_features=len(cols), params=json.dumps({"rounds": rounds, "reused": "LightGBM"}))
            del x

    # ------------------------------------------------------------------ 5. GraphSAGE
    gnn_info = {}
    if not args.skip_gnn:
        from fraudgraph import gnn
        for protocol in PROTOCOLS:
            for devices in (True, False):
                variant = "with devices" if devices else "without devices"
                types = graph.variant_types(protocol, devices)
                log(f"GraphSAGE, {protocol} protocol, {variant} (entity types: {', '.join(types)})")
                pred, info = gnn.train_graphsage(
                    dense[protocol], y, t, entities, types, fit_rows, val_rows, split.label_limit,
                    use_labels=(protocol == "standard"), cfg=cfg, log=log)
                gnn_info[f"{protocol}, {variant}"] = info
                record("GraphSAGE", protocol, pred, variant, n_features=dense[protocol].shape[1],
                       params=json.dumps(info))

    # ------------------------------------------------------------------ 6. outputs
    res = pd.DataFrame(results)
    res.to_csv(out("model_results.csv"), index=False)
    np.savez_compressed(out("validation_predictions.npz"),
                        TransactionID=df["TransactionID"].to_numpy()[val], y=y_val,
                        amount=amount_val, **preds)
    summary = {
        "config": cfg.to_dict(), "preset": args.preset, "eda": eda_out, "leakage_audit": audit,
        "split": split_summary, "preprocessing": prep_notes, "rules": rule_summary,
        "clusters": cluster_summary, "entities_removed_as_too_common": removed,
        "graph": stats, "graphsage": gnn_info, "imbalance_experiment": imbalance,
        "runtime_minutes": round((time.time() - started) / 60, 1),
        "peak_memory_gb": peak_memory_gb(),
    }
    with open(out("summary.json"), "w") as f:
        json.dump(jsonable(summary), f, indent=2)
    with open(out("report_tables.md"), "w") as f:
        f.write(report_tables(res, summary))
    log(f"done in {summary['runtime_minutes']} minutes; see {out('report_tables.md')}")
    print("\n" + open(out("report_tables.md")).read())


def report_tables(res, s):
    """The tables of the progress report, filled from this run."""
    def cell(model, protocol, metric):
        rows = res[(res["model"] == model) & (res["protocol"] == protocol)]
        with_dev = rows[rows["variant"] == "with devices"]
        rows = with_dev if len(with_dev) else rows
        return f"{rows.iloc[0][metric]:.4f}" if len(rows) else "not run"

    e0 = s["eda"]
    scope = ("Full labeled dataset." if e0["sample_frac"] >= 1.0 else
             f"SAMPLE RUN: {e0['sample_frac']:.0%} of cards, {e0['rows_used']:,} of "
             f"{e0['transaction_rows']:,} transactions. Not the final full-data result.")
    L = ["# Results for the progress report", "", scope,
         f"Preset: {s['preset']}. Label gap: {s['config']['gap_days']} days. "
         f"Runtime: {s['runtime_minutes']} minutes.",
         "All scores are on the validation period. The test period has not been scored.", "",
         "## Validation performance under both protocols", "",
         "| Model | PR AUC, standard | PR AUC, controlled | ROC AUC, standard | ROC AUC, controlled |",
         "| --- | --- | --- | --- | --- |"]
    for m in TABLE_ROWS:
        L.append(f"| {m} | {cell(m, 'standard', 'pr_auc')} | {cell(m, 'controlled', 'pr_auc')} | "
                 f"{cell(m, 'standard', 'roc_auc')} | {cell(m, 'controlled', 'roc_auc')} |")
    L += ["", "Graph models in this table use device nodes.", "",
          "## Drop from standard to controlled (PR AUC)", "",
          "| Model | Standard | Controlled | Absolute drop | Relative drop |", "| --- | --- | --- | --- | --- |"]
    for m in TABLE_ROWS:
        a, b = cell(m, "standard", "pr_auc"), cell(m, "controlled", "pr_auc")
        if "not run" in (a, b):
            continue
        a, b = float(a), float(b)
        L.append(f"| {m} | {a:.4f} | {b:.4f} | {a - b:.4f} | {(a - b) / a:.1%} |")
    L += ["", "## Recall and fraud amount caught at a 1% false positive rate", "",
          "| Model | Protocol | Variant | Recall | Fraud amount caught |", "| --- | --- | --- | --- | --- |"]
    for _, r in res.iterrows():
        L.append(f"| {r['model']} | {r['protocol']} | {r['variant'] or '-'} | "
                 f"{r['recall_at_1pct_fpr']:.4f} | {r['fraud_amount_caught_at_1pct_fpr']:.4f} |")
    g = res[res["variant"] != ""]
    if len(g):
        L += ["", "## Graph models with and without device nodes (PR AUC)", "",
              "| Model | Protocol | With device nodes | Without device nodes |", "| --- | --- | --- | --- |"]
        for (m, p), part in g.groupby(["model", "protocol"], sort=False):
            v = dict(zip(part["variant"], part["pr_auc"]))
            L.append(f"| {m} | {p} | {v.get('with devices', float('nan')):.4f} | "
                     f"{v.get('without devices', float('nan')):.4f} |")
    r, c = s["rules"], s["clusters"]
    lift = "none" if r["highest_lift"] is None else f"{r['highest_lift']:.2f}"
    L += ["", "## Pattern discovery and graph construction", "", "| Item | Value |", "| --- | --- |",
          f"| Class association rules kept after filtering | {r['rules_kept']} |",
          f"| Highest lift among the kept rules | {lift} ({r['top_rule']}) |",
          f"| Fraud clusters found by HDBSCAN | {c['clusters']} "
          f"({c['noise_share']:.1%} of {c['fraud_cases_clustered']:,} fraud cases left as noise) |"]
    for name, st in s["graph"].items():
        L.append(f"| Graph size, {name} | {st['nodes']:,} nodes, {st['edges']:,} edges |")
    if s["imbalance_experiment"]:
        L += ["", "## Imbalance side experiment (LightGBM, standard protocol)", "",
              "| Method | PR AUC | ROC AUC | Brier score | Note |", "| --- | --- | --- | --- | --- |"]
        for row in s["imbalance_experiment"]:
            L.append(f"| {row['method']} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
                     f"{row['brier']:.5f} | {row['note']} |")
    e, a = s["eda"], s["leakage_audit"]
    fmt = lambda v: "n/a" if v is None else f"{v:.2%}"
    L += ["", "## Data and leakage audit", "", "| Item | Value |", "| --- | --- |",
          f"| Transactions used | {e['joined_rows']:,} of {e['transaction_rows']:,} |",
          f"| Fraud transactions | {e['fraud_transactions']:,} ({e['fraud_rate']:.2%}) |",
          f"| Identity coverage | {e['identity_coverage']:.1%} |",
          f"| Time span | {e['time_span_days']:.0f} days |",
          f"| Columns dropped as sparse | {s['preprocessing']['dropped_sparse']} |",
          f"| V columns before and after correlation grouping | {s['preprocessing']['v_columns_before']} "
          f"-> {s['preprocessing']['v_columns_after']} |",
          f"| User keys | {s['preprocessing']['user_keys']:,} |",
          f"| P(fraud given previous transaction of the user key was fraud) | "
          f"{fmt(a['user_key']['p_fraud_given_previous_fraud'])} |",
          f"| P(fraud given previous transaction of the user key was legitimate) | "
          f"{fmt(a['user_key']['p_fraud_given_previous_legit'])} |",
          f"| Share of fraud in user keys with 2 or more fraud transactions | "
          f"{fmt(a['user_key']['share_of_fraud_in_groups_with_2plus_fraud'])} |"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
