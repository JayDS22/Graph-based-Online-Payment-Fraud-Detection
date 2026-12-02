"""The pipeline, stage by stage. `run_all.py` is the command-line entry point.

    1. load, split, features, graph            (Prepared)
    2. pattern discovery                       rules and clusters
    3. validation stage                        tune every model on the validation period
    4. test stage                              refit with the tuned settings, score the test period once
    5. statistics and interpretation           confidence intervals, McNemar, SHAP, errors, cases
    6. gap sensitivity                         repeat the tree models with a longer label gap
    7. outputs                                 CSV and JSON files, report tables, HTML dashboard

Nothing is tuned on the test period: stage 4 reuses the settings, boosting
rounds and epoch counts chosen in stage 3.
"""
import dataclasses
import datetime
import json
import os
import time

import numpy as np
import pandas as pd

from . import analysis, dashboard, data, eda, features, graph, models, patterns
from .split import temporal_split

PROTOCOLS = ("standard", "controlled")
VARIANTS = ("with devices", "without devices")
TREE_FAMILY = ("LightGBM", "LightGBM with graph features")
TABLE_ROWS = ["Logistic regression", "XGBoost", "LightGBM", "Isolation Forest",
              "LightGBM with graph features", "GraphSAGE"]


def key(model, protocol, variant=""):
    return f"{model}|{protocol}|{variant}"


def unkey(k):
    return k.split("|")


class Prepared:
    """Split, feature table and graph for one stage."""

    def __init__(self, df, cfg, stage, log=print, labeled=None):
        self.cfg, self.stage = cfg, stage
        self.y = df["isFraud"].to_numpy(np.int8)
        self.t = df["TransactionDT"].to_numpy(np.int64)
        self.amount = df["TransactionAmt"].to_numpy(np.float64)
        self.split = temporal_split(self.t, cfg, stage, labeled)
        self.fit, self.history, self.ev = self.split.fit, self.split.history, self.split.evaluate
        self.fit_rows, self.eval_rows = np.flatnonzero(self.fit), np.flatnonzero(self.ev)
        self.prior = float(self.y[self.fit].mean())
        self.feats, self.groups, self.user_key, self.notes = features.build_features(df, self.split, cfg, log)
        self.entities, self.removed = graph.build_entities(df, self.user_key, self.split, cfg)
        gfeats, self.gcols = graph.build_graph_features(self.entities, self.t, self.y, self.split, self.prior)
        gfeats.index = self.feats.index
        self.feats = pd.concat([self.feats, gfeats], axis=1)
        self._dense = {}

    def columns(self, protocol, variant=""):
        graph_cols = self.gcols[(protocol, variant == "with devices")] if variant else None
        return features.protocol_columns(self.groups, protocol, graph_cols)

    def matrix(self, cols):
        return self.feats[cols].to_numpy(np.float32)

    def dense(self, protocol):
        if protocol not in self._dense:
            self._dense[protocol] = features.dense_matrix(self.feats, self.columns(protocol), self.fit)
        return self._dense[protocol]


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# --------------------------------------------------------------------------- stage 3: validation
def validate(prep, log, skip_gnn=False, skip_imbalance=False):
    cfg, y, fit, ev = prep.cfg, prep.y, prep.fit, prep.ev
    y_fit, y_ev, amount_ev = y[fit], y[ev], prep.amount[ev]
    rows, preds, tuned, imbalance, gnn_info = [], {}, {}, [], {}
    gpu = has_gpu()

    def record(model, protocol, pred, params, variant=""):
        k = key(model, protocol, variant)
        preds[k], tuned[k] = np.asarray(pred, dtype=np.float32), params
        row = {"stage": "validation", "model": model, "protocol": protocol, "variant": variant}
        row.update(models.evaluate(y_ev, pred, amount_ev))
        rows.append(row)
        log(f"  {model:<30} {protocol:<10} {variant:<16} PR AUC {row['pr_auc']:.4f}  ROC AUC {row['roc_auc']:.4f}")

    for protocol in PROTOCOLS:
        cols = prep.columns(protocol)
        log(f"validation: tabular models, {protocol} protocol ({len(cols)} features)")
        x, d = prep.matrix(cols), prep.dense(protocol)
        x_fit, x_ev = x[fit], x[ev]
        record("Logistic regression", protocol, *models.tune_logreg(d[fit], y_fit, d[ev], y_ev, cfg))
        record("XGBoost", protocol, *models.tune_xgb(x_fit, y_fit, x_ev, y_ev, cfg, gpu))
        record("LightGBM", protocol, *models.tune_lgbm(x_fit, y_fit, x_ev, y_ev, cfg))
        record("Isolation Forest", protocol, *models.tune_iforest(d[prep.history], d[ev], y_ev, cfg))
        if protocol == "standard" and not skip_imbalance:
            log("validation: imbalance side experiment (LightGBM, standard protocol)")
            cat_idx = [i for i, c in enumerate(cols) if c.endswith("_code")]
            imbalance = models.imbalance_experiment(x_fit, y_fit, x_ev, y_ev, d[fit], d[ev], cat_idx,
                                                    tuned[key("LightGBM", protocol)], cfg)
        del x, x_fit, x_ev

    for protocol in PROTOCOLS:
        base = tuned[key("LightGBM", protocol)]
        for variant in VARIANTS:
            x = prep.matrix(prep.columns(protocol, variant))
            pred, rounds = models.fit_lgbm(x[fit], y_fit, x[ev], y_ev, base, cfg)
            record("LightGBM with graph features", protocol, pred, dict(base, rounds=rounds, reused="LightGBM"), variant)
            del x

    if not skip_gnn:
        from . import gnn
        for protocol in PROTOCOLS:
            for variant in VARIANTS:
                types = graph.variant_types(protocol, variant == "with devices")
                log(f"validation: GraphSAGE, {protocol} protocol, {variant} (entity types: {', '.join(types)})")
                pred, info = gnn.train_graphsage(prep.dense(protocol), y, prep.t, prep.entities, types,
                                                 prep.fit_rows, prep.eval_rows, prep.split.label_limit,
                                                 use_labels=(protocol == "standard"), cfg=cfg, log=log)
                gnn_info[f"{protocol}, {variant}"] = info
                record("GraphSAGE", protocol, pred, {"epochs": info["best_epoch"]}, variant)
    return rows, preds, tuned, imbalance, gnn_info


# --------------------------------------------------------------------------- stage 4: test
def fit_and_score(prep, k, params, log, gpu=False):
    """Refit one model with its tuned settings and score the stage's evaluation rows.

    Returns (scores, LightGBM booster or None, feature columns).
    """
    model, protocol, variant = unkey(k)
    cfg, y, fit, ev = prep.cfg, prep.y, prep.fit, prep.ev
    cols = prep.columns(protocol, variant if model == "LightGBM with graph features" else "")
    if model in TREE_FAMILY:
        x = prep.matrix(cols)
        booster = models.final_lgbm(x[fit], y[fit], params, cfg)
        return booster.predict(x[ev]), booster, cols
    if model == "XGBoost":
        x = prep.matrix(cols)
        return models.final_xgb(x[fit], y[fit], x[ev], params, cfg, gpu), None, cols
    d = prep.dense(protocol)
    if model == "Logistic regression":
        return models.final_logreg(d[fit], y[fit], d[ev], params), None, cols
    if model == "Isolation Forest":
        return models.final_iforest(d[prep.history], d[ev], params, cfg), None, cols
    if model == "GraphSAGE":
        from . import gnn
        types = graph.variant_types(protocol, variant == "with devices")
        pred, _ = gnn.train_graphsage(d, y, prep.t, prep.entities, types, prep.fit_rows, prep.eval_rows,
                                      prep.split.label_limit, use_labels=(protocol == "standard"),
                                      cfg=cfg, log=lambda *_: None, fixed_epochs=int(params["epochs"]))
        return pred, None, cols
    raise ValueError(model)


def final_test(prep, tuned, log):
    y_ev, amount_ev = prep.y[prep.ev], prep.amount[prep.ev]
    rows, preds, boosters = [], {}, {}
    gpu = has_gpu()
    for k, params in tuned.items():
        model, protocol, variant = unkey(k)
        pred, booster, cols = fit_and_score(prep, k, params, log, gpu)
        preds[k] = np.asarray(pred, dtype=np.float32)
        if booster is not None:
            boosters[k] = (booster, cols)
        row = {"stage": "test", "model": model, "protocol": protocol, "variant": variant}
        row.update(models.evaluate(y_ev, pred, amount_ev))
        rows.append(row)
        log(f"  {model:<30} {protocol:<10} {variant:<16} PR AUC {row['pr_auc']:.4f}  ROC AUC {row['roc_auc']:.4f}")
    return rows, preds, boosters


def best_tree(val_rows, protocol):
    """The LightGBM-family model with the best validation PR AUC under a protocol."""
    cands = [r for r in val_rows if r["protocol"] == protocol and r["model"] in TREE_FAMILY]
    best = max(cands, key=lambda r: r["pr_auc"])
    return key(best["model"], protocol, best["variant"])


# --------------------------------------------------------------------------- stages 5 and 6
def test_statistics(prep, test_rows, preds, cfg, log):
    y_ev = prep.y[prep.ev]
    pairs = []
    for protocol in PROTOCOLS:
        base = key("LightGBM", protocol)
        pairs += [(key("LightGBM with graph features", protocol, "with devices"), base),
                  (key("GraphSAGE", protocol, "with devices"), base)]
    log(f"test: bootstrap confidence intervals ({cfg.n_boot} resamples)")
    boot = analysis.bootstrap(y_ev, preds, pairs, cfg.n_boot, cfg.seed)
    for row in test_rows:
        ci = boot["models"][key(row["model"], row["protocol"], row["variant"])]
        row["pr_auc_ci_low"], row["pr_auc_ci_high"] = ci["pr_auc_ci"]
        row["roc_auc_ci_low"], row["roc_auc_ci_high"] = ci["roc_auc_ci"]
    tests = []
    for protocol in PROTOCOLS:
        ranked = sorted((r for r in test_rows if r["protocol"] == protocol and r["variant"] != "without devices"),
                        key=lambda r: -r["pr_auc"])
        if len(ranked) >= 2:
            a, b = (key(r["model"], protocol, r["variant"]) for r in ranked[:2])
            result = analysis.mcnemar(y_ev, preds[a], preds[b])
            tests.append(dict(result, protocol=protocol, a=a, b=b))
    return {"n_boot": boot["n_boot"], "paired_differences": boot["pairs"], "mcnemar": tests}


def interpret(prep, df, val_rows, preds, boosters, rules, cfg, log):
    """SHAP attribution, rule comparison, error analysis and explained cases on the test period."""
    ev = prep.ev
    y_ev, df_ev = prep.y[ev], df.loc[ev]
    shap_out, shap_tables, errors, cases = {}, {}, {}, []
    for protocol in PROTOCOLS:
        k = best_tree(val_rows, protocol)
        booster, cols = boosters[k]
        x_ev = prep.matrix(cols)[ev]
        table, group_share, n = analysis.shap_attribution(booster, x_ev, cols, prep.groups, cfg.shap_sample, cfg.seed)
        shap_tables[protocol] = table
        shap_out[protocol] = {"model": k, "rows": n, "group_share": group_share,
                              "top": table.head(15).to_dict("records")}
        segments, overall = analysis.error_analysis(df_ev, y_ev, preds[k])
        errors[protocol] = {"model": k, "overall": overall, "segments": segments}
        if protocol == "standard":
            cases = analysis.explain_cases(booster, x_ev, cols, df_ev, prep.feats.loc[ev], y_ev, preds[k], rules)
        log(f"  SHAP on {k}: " + ", ".join(f"{g} {s:.0%}" for g, s in group_share.items()))
    return shap_out, shap_tables, analysis.rules_vs_shap(rules, shap_tables), errors, cases


def gap_sensitivity(df, cfg, tuned, test_rows, log):
    """Refit the two tree models with a longer label gap and compare test PR AUC."""
    longer = dataclasses.replace(cfg, gap_days=cfg.sensitivity_gap_days)
    log(f"sensitivity: rebuilding features with a {longer.gap_days}-day label gap")
    prep = Prepared(df, longer, "test", log=lambda *_: None)
    y_ev, amount_ev = prep.y[prep.ev], prep.amount[prep.ev]
    base = {key(r["model"], r["protocol"], r["variant"]): r["pr_auc"] for r in test_rows}
    out = []
    for protocol in PROTOCOLS:
        for model, variant in (("LightGBM", ""), ("LightGBM with graph features", "with devices")):
            k = key(model, protocol, variant)
            pred, _, _ = fit_and_score(prep, k, tuned[k], log)
            score = models.evaluate(y_ev, pred, amount_ev)["pr_auc"]
            out.append({"model": model, "protocol": protocol, "variant": variant,
                        f"pr_auc_gap_{cfg.gap_days}": base[k], f"pr_auc_gap_{longer.gap_days}": score,
                        "fit_rows": int(prep.fit.sum())})
            log(f"  {model:<30} {protocol:<10} gap {cfg.gap_days}: {base[k]:.4f}  gap {longer.gap_days}: {score:.4f}")
    return out


# --------------------------------------------------------------------------- driver
def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def peak_memory_gb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    except ImportError:          # not available on Windows
        return None


def run(cfg, preset="standard", skip_gnn=False, skip_imbalance=False, skip_final=False):
    os.makedirs(cfg.out_dir, exist_ok=True)
    out = lambda name: os.path.join(cfg.out_dir, name)
    started = time.time()

    def log(msg):
        print(f"[{time.time() - started:6.0f}s] {msg}", flush=True)

    # 1. data, split, features, graph
    log("loading and joining the tables")
    df, shapes = data.load_raw(cfg.data_dir, cfg.sample_frac, cfg.seed)
    if shapes["synthetic"]:
        log("SYNTHETIC DATA: this run tests the code. Its scores are not project results.")
    if cfg.sample_frac < 1.0:
        log(f"SAMPLE RUN: {cfg.sample_frac:.0%} of cards, {shapes['rows_used']:,} of "
            f"{shapes['transaction_rows']:,} transactions")
    log("validation stage: building features and the graph")
    prep = Prepared(df, cfg, "validation", log)
    log(f"rows: {len(df):,}; labeled training rows: {len(prep.fit_rows):,}; validation rows: {len(prep.eval_rows):,}")
    eda_out = eda.eda_summary(df, shapes)
    audit = eda.leakage_audit(df, prep.user_key)
    splits = {"validation stage": prep.split.summary(prep.t, prep.y)}
    graph_stats = {}
    for protocol in PROTOCOLS:
        for variant in VARIANTS:
            name = f"{protocol}, {'with' if variant == 'with devices' else 'without'} device nodes"
            graph_stats[name] = graph.graph_stats(prep.entities, graph.variant_types(protocol, variant == "with devices"))

    # 2. pattern discovery
    log("mining class association rules (FP-Growth)")
    rules, rule_summary = patterns.mine_fraud_rules(df, prep.y, prep.fit_rows, cfg)
    rules.to_csv(out("fraud_rules.csv"), index=False)
    log("clustering fraud cases (HDBSCAN)")
    fraud_rows = prep.fit_rows[prep.y[prep.fit] == 1]
    cluster_profile, cluster_labels, cluster_summary = patterns.cluster_fraud(prep.feats, df, fraud_rows, cfg)
    cluster_profile.to_csv(out("fraud_clusters.csv"), index=False)
    pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[fraud_rows],
                  "cluster": cluster_labels}).to_csv(out("fraud_cluster_assignments.csv"), index=False)
    log(f"  {rule_summary['rules_kept']} rules kept; {cluster_summary['clusters']} clusters")

    # 3. validation
    val_rows, val_preds, tuned, imbalance, gnn_info = validate(prep, log, skip_gnn, skip_imbalance)
    np.savez_compressed(out("validation_predictions.npz"),
                        TransactionID=df["TransactionID"].to_numpy()[prep.ev], y=prep.y[prep.ev],
                        **{k.replace("|", "__").replace(" ", "_"): v for k, v in val_preds.items()})
    prep_notes, removed = prep.notes, prep.removed
    summary = {
        "generated": datetime.date.today().isoformat(), "preset": preset, "config": cfg.to_dict(),
        "eda": eda_out, "leakage_audit": audit, "preprocessing": prep_notes,
        "rules": dict(rule_summary, top=rules.head(15).to_dict("records")),
        "clusters": dict(cluster_summary, profile=cluster_profile.to_dict("records")),
        "entities_removed_as_too_common": removed, "graph": graph_stats, "graphsage": gnn_info,
        "imbalance_experiment": imbalance, "tuned": tuned, "final_evaluation": not skip_final,
    }
    all_rows = list(val_rows)

    # 4 to 6. test, statistics, interpretation, sensitivity
    if not skip_final:
        del prep
        log("test stage: rebuilding features with training + validation as history")
        prep = Prepared(df, cfg, "test", lambda *_: None)
        splits["test stage"] = prep.split.summary(prep.t, prep.y)
        log(f"test stage: refitting {len(tuned)} models with their tuned settings "
            f"({len(prep.fit_rows):,} fit rows, {len(prep.eval_rows):,} test rows)")
        test_rows, test_preds, boosters = final_test(prep, tuned, log)
        np.savez_compressed(out("test_predictions.npz"),
                            TransactionID=df["TransactionID"].to_numpy()[prep.ev], y=prep.y[prep.ev],
                            **{k.replace("|", "__").replace(" ", "_"): v for k, v in test_preds.items()})
        summary["statistics"] = test_statistics(prep, test_rows, test_preds, cfg, log)
        log("test: SHAP attribution, rule comparison, error analysis")
        shap_out, shap_tables, rule_cmp, errors, cases = interpret(prep, df, val_rows, test_preds, boosters,
                                                                   rules, cfg, log)
        for protocol, table in shap_tables.items():
            table.to_csv(out(f"shap_importance_{protocol}.csv"), index=False)
        summary.update(shap=shap_out, rules_vs_shap=rule_cmp, errors=errors, cases=cases)
        del prep
        summary["gap_sensitivity"] = gap_sensitivity(df, cfg, tuned, test_rows, log)
        all_rows += test_rows

    # 7. outputs
    summary.update(split=splits, results=all_rows,
                   runtime_minutes=round((time.time() - started) / 60, 1), peak_memory_gb=peak_memory_gb())
    summary = jsonable(summary)
    pd.DataFrame(all_rows).to_csv(out("model_results.csv"), index=False)
    if imbalance:
        pd.DataFrame(imbalance).to_csv(out("imbalance_experiment.csv"), index=False)
    with open(out("eda_summary.md"), "w") as f:
        f.write(eda.to_markdown(eda_out, audit, splits["validation stage"]))
    with open(out("summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    from .report import report_tables
    with open(out("report_tables.md"), "w") as f:
        f.write(report_tables(summary))
    dashboard.build(summary, out("dashboard.html"))
    log(f"done in {summary['runtime_minutes']} minutes")
    log(f"dashboard: {out('dashboard.html')}   tables: {out('report_tables.md')}")
    return summary
