"""Markdown tables for the written report, built from a run's summary."""

MODELS = ["Logistic regression", "XGBoost", "LightGBM", "Isolation Forest",
          "LightGBM with graph features", "GraphSAGE"]


def _pick(results, stage, model, protocol):
    rows = [r for r in results if r["stage"] == stage and r["model"] == model and r["protocol"] == protocol]
    with_dev = [r for r in rows if r["variant"] == "with devices"]
    rows = with_dev or rows
    return rows[0] if rows else None


def _name(k):
    model, protocol, variant = k.split("|")
    return f"{model} ({variant})" if variant else model


def scope_line(s):
    e = s["eda"]
    if e.get("synthetic"):
        return "SYNTHETIC TEST DATA. These numbers check the code and are not project results."
    if e["sample_frac"] < 1.0:
        return (f"SAMPLE RUN: {e['sample_frac']:.0%} of cards, {e['rows_used']:,} of "
                f"{e['transaction_rows']:,} transactions. Not the final full-data result.")
    return "Full labeled dataset."


def report_tables(s):
    res = s["results"]
    fmt = lambda v, d=4: "n/a" if v is None else f"{v:.{d}f}"
    pct = lambda v: "n/a" if v is None else f"{v:.2%}"
    L = ["# Results", "", scope_line(s),
         f"Preset: {s['preset']}. Label gap: {s['config']['gap_days']} days. "
         f"Runtime: {s['runtime_minutes']} minutes. Generated {s['generated']}.", ""]

    for stage, title in (("validation", "Validation period (used for tuning)"),
                         ("test", "Test period (scored once, with 95% bootstrap intervals)")):
        if not any(r["stage"] == stage for r in res):
            continue
        L += [f"## {title}", "",
              "| Model | PR AUC, standard | PR AUC, controlled | ROC AUC, standard | ROC AUC, controlled |",
              "| --- | --- | --- | --- | --- |"]
        for m in MODELS:
            a, b = _pick(res, stage, m, "standard"), _pick(res, stage, m, "controlled")
            if not a and not b:
                continue

            def cell(r, metric):
                if not r:
                    return "not run"
                text = fmt(r[metric])
                if f"{metric}_ci_low" in r:
                    text += f" ({fmt(r[metric + '_ci_low'])} to {fmt(r[metric + '_ci_high'])})"
                return text
            L.append(f"| {m} | {cell(a, 'pr_auc')} | {cell(b, 'pr_auc')} | {cell(a, 'roc_auc')} | {cell(b, 'roc_auc')} |")
        L += ["", "Graph models in this table use device nodes.", ""]

    stage = "test" if s.get("final_evaluation") else "validation"
    L += [f"## Drop from standard to controlled ({stage} PR AUC)", "",
          "| Model | Standard | Controlled | Absolute drop | Relative drop |", "| --- | --- | --- | --- | --- |"]
    for m in MODELS:
        a, b = _pick(res, stage, m, "standard"), _pick(res, stage, m, "controlled")
        if a and b:
            d = a["pr_auc"] - b["pr_auc"]
            L.append(f"| {m} | {fmt(a['pr_auc'])} | {fmt(b['pr_auc'])} | {fmt(d)} | {d / a['pr_auc']:.1%} |")

    st = s.get("statistics")
    if st:
        L += ["", "## Do graph methods add to LightGBM? (test PR AUC difference, paired bootstrap)", "",
              "| Comparison | Protocol | Difference | 95% interval | Resamples where the graph model wins |",
              "| --- | --- | --- | --- | --- |"]
        for p in st["paired_differences"]:
            L.append(f"| {_name(p['a'])} minus {_name(p['b'])} | {p['a'].split('|')[1]} | "
                     f"{p['pr_auc_difference']:+.4f} | {p['ci'][0]:+.4f} to {p['ci'][1]:+.4f} | "
                     f"{p['share_of_resamples_where_a_wins']:.0%} |")
        L += ["", "## McNemar's test on the two best models per protocol (decisions at 1% false positive rate)", "",
              "| Protocol | Model A | Model B | Only A correct | Only B correct | p-value |",
              "| --- | --- | --- | --- | --- | --- |"]
        for t in st["mcnemar"]:
            L.append(f"| {t['protocol']} | {_name(t['a'])} | {_name(t['b'])} | {t['only_a_correct']} | "
                     f"{t['only_b_correct']} | {t['p_value']:.4f} |")

    if s.get("gap_sensitivity"):
        g0 = s["config"]["gap_days"]
        g1 = s["config"]["sensitivity_gap_days"]
        L += ["", f"## Label gap sensitivity (test PR AUC, {g0} versus {g1} days)", "",
              f"| Model | Protocol | Gap {g0} days | Gap {g1} days | Change |", "| --- | --- | --- | --- | --- |"]
        for r in s["gap_sensitivity"]:
            a, b = r[f"pr_auc_gap_{g0}"], r[f"pr_auc_gap_{g1}"]
            L.append(f"| {r['model']} | {r['protocol']} | {fmt(a)} | {fmt(b)} | {b - a:+.4f} |")

    if s.get("shap"):
        L += ["", "## SHAP attribution by feature group (share of mean absolute SHAP)", "",
              "| Feature group | Standard | Controlled |", "| --- | --- | --- |"]
        groups = list(s["shap"]["standard"]["group_share"])
        for g in groups:
            L.append(f"| {g} | {s['shap']['standard']['group_share'][g]:.1%} | "
                     f"{s['shap']['controlled']['group_share'][g]:.1%} |")
        L += ["", f"Models: {_name(s['shap']['standard']['model'])} (standard), "
              f"{_name(s['shap']['controlled']['model'])} (controlled).", "",
              "## Rule attributes compared with SHAP ranks", "",
              "| Attribute | Top rules using it | Best SHAP rank, standard | Best SHAP rank, controlled |",
              "| --- | --- | --- | --- |"]
        for r in s["rules_vs_shap"]:
            L.append(f"| {r['attribute']} | {r['rules_using_it']} of {r['rules_considered']} | "
                     f"{r.get('best_shap_rank_standard') or 'not a feature'} | "
                     f"{r.get('best_shap_rank_controlled') or 'not a feature'} |")

    if s.get("errors"):
        L += ["", "## Errors by segment at a 1% false positive rate (controlled protocol, test period)", "",
              "| Attribute | Segment | Transactions | Fraud | Recall | False positive rate |",
              "| --- | --- | --- | --- | --- | --- |"]
        for r in s["errors"]["controlled"]["segments"]:
            L.append(f"| {r['attribute']} | {r['segment']} | {r['transactions']:,} | {r['fraud']:,} | "
                     f"{pct(r['recall'])} | {pct(r['false_positive_rate'])} |")

    r, c = s["rules"], s["clusters"]
    lift = "none" if r["highest_lift"] is None else f"{r['highest_lift']:.2f}"
    L += ["", "## Pattern discovery and graph construction", "", "| Item | Value |", "| --- | --- |",
          f"| Class association rules kept after filtering | {r['rules_kept']} |",
          f"| Highest lift among the kept rules | {lift} ({r['top_rule']}) |",
          f"| Fraud clusters found by HDBSCAN | {c['clusters']} "
          f"({c['noise_share']:.1%} of {c['fraud_cases_clustered']:,} fraud cases left as noise) |"]
    for name, g in s["graph"].items():
        L.append(f"| Graph size, {name} | {g['nodes']:,} nodes, {g['edges']:,} edges |")

    if s.get("imbalance_experiment"):
        L += ["", "## Imbalance side experiment (LightGBM, standard protocol, validation period)", "",
              "| Method | PR AUC | ROC AUC | Brier score | Note |", "| --- | --- | --- | --- | --- |"]
        for row in s["imbalance_experiment"]:
            L.append(f"| {row['method']} | {fmt(row['pr_auc'])} | {fmt(row['roc_auc'])} | "
                     f"{row['brier']:.5f} | {row['note']} |")

    e, a, p = s["eda"], s["leakage_audit"], s["preprocessing"]
    L += ["", "## Data and leakage audit", "", "| Item | Value |", "| --- | --- |",
          f"| Transactions used | {e['joined_rows']:,} of {e['transaction_rows']:,} |",
          f"| Fraud transactions | {e['fraud_transactions']:,} ({e['fraud_rate']:.2%}) |",
          f"| Identity coverage | {e['identity_coverage']:.1%} |",
          f"| Time span | {e['time_span_days']:.0f} days |",
          f"| Columns dropped as sparse | {p['dropped_sparse']} |",
          f"| V columns before and after correlation grouping | {p['v_columns_before']} -> {p['v_columns_after']} |",
          f"| User keys | {p['user_keys']:,} |",
          f"| P(fraud given previous transaction of the user key was fraud) | "
          f"{pct(a['user_key']['p_fraud_given_previous_fraud'])} |",
          f"| P(fraud given previous transaction of the user key was legitimate) | "
          f"{pct(a['user_key']['p_fraud_given_previous_legit'])} |",
          f"| Share of fraud in user keys with 2 or more fraud transactions | "
          f"{pct(a['user_key']['share_of_fraud_in_groups_with_2plus_fraud'])} |"]
    return "\n".join(L) + "\n"
