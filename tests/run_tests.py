"""Run every test and write the outcome to tests/TEST_RESULTS.md.

    python tests/run_tests.py              # write a fresh results file
    python tests/run_tests.py --append     # add a section for another environment

Everything here runs on synthetic data from tests/make_synthetic.py. The file
records whether the code is correct. It contains no project results.
"""
import argparse
import contextlib
import datetime
import importlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

PACKAGES = ["numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "mlxtend", "optuna",
            "imblearn", "torch", "torch_geometric"]

CHECKS = {
    "test_split_is_by_time_and_gap_hides_labels":
        "Train, validation and test do not overlap in time; no label inside the gap is usable",
    "test_later_stages_never_fit_on_the_rows_they_score":
        "The test and submission stages fit only on earlier rows and hide labels inside the gap",
    "test_bootstrap_intervals_cover_the_estimate_and_rank_models":
        "Bootstrap intervals contain the point estimate; paired differences have the right sign",
    "test_mcnemar_counts_discordant_decisions":
        "McNemar's test counts the decisions on which two models disagree",
    "test_feature_groups_and_error_segments":
        "Features map to the right attribution group; segment error counts add up",
    "test_rule_attributes_map_to_shap_ranks":
        "Rule attributes are matched to the model features that carry them",
    "test_dashboard_is_self_contained_and_labels_synthetic_runs":
        "The dashboard loads nothing from the network and marks synthetic runs",
    "test_user_key_aggregates_match_brute_force":
        "Velocity and amount aggregates equal a loop over strictly earlier rows",
    "test_label_statistics_respect_the_delay":
        "Label features read only labels older than the delay; later labels cannot change them",
    "test_graph_features_match_brute_force":
        "Entity degree, cards per device and component size equal brute-force values on earlier rows",
    "test_common_entities_are_removed":
        "Entities above the degree cap are dropped from the graph",
    "test_card_sample_keeps_whole_cards_and_is_deterministic":
        "Sample mode keeps or drops whole cards and is reproducible",
    "test_sampled_neighbors_are_strictly_earlier":
        "GraphSAGE samples only earlier transactions of the same entity; neighbor labels respect the delay",
    "test_planted_rule_is_recovered_with_correct_lift":
        "FP-Growth finds a planted fraud rule; confidence and lift equal direct counts",
    "test_clustering_separates_two_planted_groups":
        "HDBSCAN separates two planted groups of fraud cases",
    "test_metrics_and_probability_correction":
        "Recall at 1% false positive rate and the undersampling probability correction are exact",
    "test_shuffled_labels_are_not_predictable":
        "With shuffled labels every model falls to the base rate, so no feature sees its own or a future label",
}


def versions():
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = getattr(importlib.import_module(name), "__version__", "installed")
        except Exception:
            out[name] = "not installed"
    return out


def run_unit_tests():
    rows, leak = [], None
    for module_name in ("test_no_future", "test_patterns", "test_analysis", "test_label_permutation"):
        module = importlib.import_module(module_name)
        for name in sorted(n for n in vars(module) if n.startswith("test_")):
            buf, start = io.StringIO(), time.time()
            warnings.simplefilter("ignore")        # some libraries reset the filters on import
            try:
                with contextlib.redirect_stdout(buf):
                    if name == "test_shuffled_labels_are_not_predictable":
                        leak = module.leak_check()
                        module.assert_no_leak(*leak)
                    else:
                        getattr(module, name)()
                status = "skipped (torch not installed)" if "skipped" in buf.getvalue() else "pass"
            except Exception:
                status = "FAIL: " + traceback.format_exc().strip().splitlines()[-1]
            rows.append((name, status, time.time() - start))
            print(f"{status:<8} {name}", flush=True)
    return rows, leak


def smoke_run(data_dir, label, extra, has_torch, submission=False):
    out_dir = tempfile.mkdtemp(prefix="smoke_")
    cmd = [sys.executable, "-W", "ignore", os.path.join(ROOT, "run_all.py"), "--data-dir", data_dir,
           "--out-dir", out_dir, "--preset", "fast", "--trials", "1"] + extra
    if not has_torch:
        cmd.append("--skip-gnn")
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode == 0 and submission:
        proc = subprocess.run([sys.executable, "-W", "ignore", os.path.join(ROOT, "make_submission.py"),
                               "--data-dir", data_dir, "--results", out_dir], capture_output=True, text=True, cwd=ROOT)
    row = {"run": label + ("" if has_torch else ", GraphSAGE skipped"), "status": "pass" if proc.returncode == 0 else "FAIL"}
    summary_path = os.path.join(out_dir, "summary.json")
    if proc.returncode == 0 and os.path.exists(summary_path):
        s = json.load(open(summary_path))
        stages = sorted({r["stage"] for r in s["results"]})
        outputs = [name for name in ("dashboard.html", "report_tables.md", "submission.csv")
                   if os.path.exists(os.path.join(out_dir, name))]
        row.update(rows=f"{s['eda']['rows_used']:,} of {s['eda']['transaction_rows']:,}",
                   evaluations=f"{len(s['results'])} ({' + '.join(stages)})", outputs=", ".join(outputs),
                   minutes=s["runtime_minutes"], memory=s["peak_memory_gb"])
    else:
        row["error"] = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
    print(f"{row['status']:<8} smoke run: {row['run']}", flush=True)
    return row


def render(v, unit, leak, smoke):
    passed = sum(1 for _, s, _ in unit if s == "pass")
    skipped = sum(1 for _, s, _ in unit if s.startswith("skipped"))
    failed = len(unit) - passed - skipped
    L = [f"## Environment: Python {v['python']}, pandas {v['pandas']}, NumPy {v['numpy']}, "
         f"scikit-learn {v['sklearn']}", "",
         f"Unit tests: {passed} passed, {skipped} skipped, {failed} failed. "
         f"Smoke runs: {sum(r['status'] == 'pass' for r in smoke)} of {len(smoke)} passed.", "",
         "| Package | Version |", "| --- | --- |"]
    L += [f"| {k} | {val} |" for k, val in v.items()]
    L += ["", "### Unit tests", "", "| Test | What it checks | Status | Seconds |", "| --- | --- | --- | --- |"]
    L += [f"| `{name}` | {CHECKS.get(name, '')} | {status} | {secs:.1f} |" for name, status, secs in unit]
    if leak:
        real, shuffled = leak
        L += ["", "### Leak check with shuffled labels (synthetic data)", "",
              "If a feature could see a row's own label, a model would still score well after the labels are "
              "shuffled. Both models fall to the base rate.", "",
              "| Model | Validation PR AUC, real labels | Validation PR AUC, shuffled labels |",
              "| --- | --- | --- |",
              f"| Base rate (no skill) | {real['base_rate']:.3f} | {shuffled['base_rate']:.3f} |"]
        for key, name in (("lightgbm_with_graph", "LightGBM with graph features"), ("graphsage", "GraphSAGE")):
            if key in real:
                L.append(f"| {name} | {real[key]:.3f} | {shuffled[key]:.3f} |")
    L += ["", "### End-to-end smoke runs (synthetic data)", "",
          "The whole pipeline is run through `run_all.py`: validation, test, statistics, SHAP, gap "
          "sensitivity and the dashboard. Only completion is recorded here; scores on synthetic data "
          "are not results.", "",
          "| Run | Rows used | Model evaluations | Key outputs written | Minutes | Peak memory (GB) | Status |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in smoke:
        if "error" in r:
            L.append(f"| {r['run']} |  |  |  |  |  | FAIL: {r['error'][0]} |")
        else:
            L.append(f"| {r['run']} | {r['rows']} | {r['evaluations']} | {r['outputs']} | {r['minutes']} | "
                     f"{r['memory']} | {r['status']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--append", action="store_true", help="add a section instead of rewriting the file")
    ap.add_argument("--out", default=os.path.join(HERE, "TEST_RESULTS.md"))
    ap.add_argument("--rows", type=int, default=30_000, help="synthetic rows for the smoke runs")
    args = ap.parse_args()

    v = versions()
    unit, leak = run_unit_tests()
    from make_synthetic import generate_with_test, write
    with tempfile.TemporaryDirectory() as data_dir:
        write(data_dir, *generate_with_test(args.rows, seed=0))
        has_torch = v["torch"] != "not installed"
        smoke = [smoke_run(data_dir, "Full pipeline, then Kaggle submission file", [], has_torch, submission=True),
                 smoke_run(data_dir, "Sample mode, 50% of cards", ["--sample-frac", "0.5"], has_torch)]

    header = ("# Test results\n\n"
              f"Generated by `python tests/run_tests.py`. Last run: {datetime.date.today().isoformat()}.\n\n"
              "These are software tests. They run on synthetic data made by `tests/make_synthetic.py`, "
              "which copies the IEEE-CIS column layout. **No number in this file is a project result.** "
              "Project results come only from running the pipeline on the real dataset.\n\n")
    section = render(v, unit, leak, smoke)
    if args.append and os.path.exists(args.out):
        with open(args.out, "a") as f:
            f.write("\n" + section)
    else:
        with open(args.out, "w") as f:
            f.write(header + section)
    print("wrote", args.out)
    failed = any(s.startswith("FAIL") for _, s, _ in unit) or any(r["status"] != "pass" for r in smoke)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
