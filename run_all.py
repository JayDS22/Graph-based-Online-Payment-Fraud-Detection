"""Run the whole project pipeline and write results plus an HTML dashboard.

    python run_all.py --data-dir /kaggle/input/ieee-fraud-detection --preset fast

Stages: data audit -> features -> pattern discovery -> validation (tuning) ->
test (scored once) -> statistics, SHAP, error analysis -> label gap sensitivity.
See fraudgraph/pipeline.py for the stage code.
"""
import argparse

from fraudgraph import pipeline
from fraudgraph.config import PRESETS, Config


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
    ap.add_argument("--skip-final", action="store_true", help="stop after the validation stage")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = Config(data_dir=args.data_dir, out_dir=args.out_dir, gap_days=args.gap_days,
                 sample_frac=args.sample_frac, **PRESETS[args.preset])
    if args.trials is not None:
        cfg.optuna_trials = args.trials
    if cfg.sample_frac < 1.0:      # "very common" is relative to the amount of data
        cfg.max_entity_degree = max(50, int(cfg.max_entity_degree * cfg.sample_frac))
    pipeline.run(cfg, args.preset, args.skip_gnn, args.skip_imbalance, args.skip_final)
    print("\n" + open(f"{cfg.out_dir}/report_tables.md").read())


if __name__ == "__main__":
    main()
