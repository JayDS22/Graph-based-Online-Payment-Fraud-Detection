"""One-command demo: generate synthetic data, run the whole pipeline, open the dashboard.

    python demo.py                 # about 3 minutes on a laptop
    python demo.py --rows 60000    # more data, slower
    python demo.py --no-open       # do not open a browser (used in CI)

The demo runs on SYNTHETIC data with the IEEE-CIS column layout. It shows that
every stage works end to end. Its scores are not fraud-detection results; the
dashboard says so at the top. For real results, point run_all.py at the Kaggle
files (see README).
"""
import argparse
import os
import sys
import tempfile
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from fraudgraph import pipeline  # noqa: E402
from fraudgraph.config import PRESETS, Config  # noqa: E402
from make_synthetic import generate_with_test, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=40_000)
    ap.add_argument("--out-dir", default="results_demo")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--skip-gnn", action="store_true")
    args = ap.parse_args()

    data_dir = tempfile.mkdtemp(prefix="synthetic_ieee_")
    print(f"generating {args.rows:,} synthetic transactions in {data_dir}")
    write(data_dir, *generate_with_test(args.rows, seed=0))

    cfg = Config(data_dir=data_dir, out_dir=args.out_dir, **PRESETS["fast"])
    pipeline.run(cfg, preset="fast", skip_gnn=args.skip_gnn)
    page = os.path.abspath(os.path.join(args.out_dir, "dashboard.html"))
    print(f"\ndemo dashboard: {page}")
    if not args.no_open:
        webbrowser.open("file://" + page)


if __name__ == "__main__":
    main()
