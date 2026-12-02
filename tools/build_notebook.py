"""Pack the project into one self-contained Kaggle notebook (notebooks/kaggle_run.ipynb)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["fraudgraph/__init__.py", "fraudgraph/config.py", "fraudgraph/data.py", "fraudgraph/split.py",
         "fraudgraph/features.py", "fraudgraph/eda.py", "fraudgraph/patterns.py", "fraudgraph/models.py",
         "fraudgraph/graph.py", "fraudgraph/gnn.py", "fraudgraph/analysis.py", "fraudgraph/report.py",
         "fraudgraph/dashboard.py", "fraudgraph/dashboard_template.html", "fraudgraph/pipeline.py",
         "run_all.py", "make_submission.py", "demo.py",
         "tests/make_synthetic.py", "tests/test_no_future.py", "tests/test_patterns.py", "tests/test_analysis.py",
         "tests/test_label_permutation.py", "tests/run_tests.py"]

INTRO = """# Graph-Based Fraud Detection in Online Payment Transactions

Runs the whole project pipeline: data audit, features, temporal split and both protocols, rule mining and
clustering, tabular models, graph features and GraphSAGE, then the test-period evaluation with confidence
intervals, SHAP, error analysis and the label-gap check. It writes an HTML dashboard and, on a full-data run,
a Kaggle submission file.

**Before running**

1. Add data: *Add Input* -> Competitions -> **IEEE-CIS Fraud Detection** (accept the rules if asked).
2. Settings: Internet **on**, Accelerator **GPU T4** (works on CPU, only slower).
3. *Run All*. The last cells show the results tables and the dashboard; `results.zip` has every output file.

`SAMPLE_FRACTION = 0.25` runs on a quarter of the cards (every transaction of a kept card stays), which is
quick and is labeled as a sample run in the output. Set it to `1.0` for the full-data run.
`PRESET = "fast"` gives preliminary numbers quickly. Use `"standard"` or `"full"` for the final run.
"""

SETUP = """import glob, importlib, os, subprocess, sys

def need(module, pip_name=None):
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or module], check=False)

for module, pip_name in [("torch_geometric", None), ("mlxtend", None), ("optuna", None),
                         ("imblearn", "imbalanced-learn"), ("xgboost", None), ("lightgbm", None)]:
    need(module, pip_name)
try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    need("hdbscan")

os.makedirs("fraudgraph", exist_ok=True)
os.makedirs("tests", exist_ok=True)

PRESET = "fast"          # "fast", "standard" or "full"
GAP_DAYS = 30            # rerun with 60 for the sensitivity check
SAMPLE_FRACTION = 0.25   # share of cards to use; set to 1.0 for the full-data run

hits = glob.glob("/kaggle/input/**/train_transaction.csv", recursive=True)
assert hits, "Add the IEEE-CIS Fraud Detection competition data to this notebook first."
DATA_DIR = os.path.dirname(hits[0])
print("data:", DATA_DIR)"""

TESTS = """# Sanity checks: past-only routines against brute-force loops, planted patterns, statistics, and a shuffled-label leak test.
!python -W ignore tests/test_no_future.py && python -W ignore tests/test_patterns.py && python -W ignore tests/test_analysis.py && python -W ignore tests/test_label_permutation.py"""

RUN = """!python -W ignore run_all.py --data-dir "$DATA_DIR" --preset $PRESET --gap-days $GAP_DAYS --sample-frac $SAMPLE_FRACTION"""

SUBMIT = """# Kaggle submission file. Only a full-data run (SAMPLE_FRACTION = 1.0) gives a file that can be submitted.
!python -W ignore make_submission.py --data-dir "$DATA_DIR" --results results"""

SHOW = """from IPython.display import HTML, Markdown, display
display(Markdown(open("results/report_tables.md").read()))
display(Markdown(open("results/eda_summary.md").read()))
!zip -qr results.zip results && echo "results.zip is ready in the Output tab (open results/dashboard.html from it)" """

nb = nbf.v4.new_notebook()
cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(SETUP),
         nbf.v4.new_markdown_cell("## Project code\n\nEach cell below writes one source file of the repository.")]
for path in FILES:
    with open(os.path.join(ROOT, path)) as f:
        cells.append(nbf.v4.new_code_cell(f"%%writefile {path}\n" + f.read().rstrip("\n")))
cells += [nbf.v4.new_markdown_cell("## Tests"), nbf.v4.new_code_cell(TESTS),
          nbf.v4.new_markdown_cell("## Run the pipeline"), nbf.v4.new_code_cell(RUN),
          nbf.v4.new_markdown_cell("## Kaggle submission"), nbf.v4.new_code_cell(SUBMIT),
          nbf.v4.new_markdown_cell("## Results"),
          nbf.v4.new_code_cell(SHOW)]
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = os.path.join(ROOT, "notebooks", "kaggle_run.ipynb")
nbf.write(nb, out)
print("wrote", out, f"({len(cells)} cells)")
