"""Write the run's results as one self-contained HTML page (no network access needed to open it)."""
import json
import os

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html")
KEEP = ["generated", "preset", "config", "eda", "leakage_audit", "preprocessing", "rules", "clusters", "graph",
        "imbalance_experiment", "final_evaluation", "statistics", "shap", "rules_vs_shap", "errors", "cases",
        "gap_sensitivity", "split", "results", "runtime_minutes", "peak_memory_gb"]


def build(summary, path):
    data = {k: summary[k] for k in KEEP if k in summary}
    title = "Graph Fraud Detection Demo" if summary["eda"].get("synthetic") else "Graph Fraud Detection Results"
    with open(TEMPLATE, encoding="utf-8") as f:
        page = f.read()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = page.replace("__TITLE__", title).replace("__DATA__", payload)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
