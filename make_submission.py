"""Write a Kaggle submission for the hidden test set.

    python run_all.py --data-dir DATA --out-dir results          # first: tunes the models
    python make_submission.py --data-dir DATA --results results  # then: writes results/submission.csv

The best standard-protocol tree model from the validation stage is refit on
every labeled row with its tuned settings, then scores Kaggle's unlabeled test
file. Features for the test file are built by the same past-only code, with the
test rows appended after the labeled rows in time order. Upload the file as a
late submission on the competition page to get the leaderboard score.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from fraudgraph import data, pipeline
from fraudgraph.config import Config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=Config.data_dir)
    ap.add_argument("--results", default="results", help="folder of a finished run_all.py run")
    args = ap.parse_args()
    started = time.time()
    log = lambda msg: print(f"[{time.time() - started:6.0f}s] {msg}", flush=True)

    with open(os.path.join(args.results, "summary.json")) as f:
        summary = json.load(f)
    known = set(Config().to_dict())
    cfg = Config(**{k: v for k, v in summary["config"].items() if k in known})
    cfg.data_dir = args.data_dir
    val_rows = [r for r in summary["results"] if r["stage"] == "validation"]
    best = pipeline.best_tree(val_rows, "standard")
    log(f"model: {best.replace('|', ', ')}")

    df, shapes = data.load_raw(cfg.data_dir, cfg.sample_frac, cfg.seed, with_kaggle_test=True)
    labeled = df["isFraud"].to_numpy() >= 0
    log(f"{int(labeled.sum()):,} labeled rows, {int((~labeled).sum()):,} rows to score")
    prep = pipeline.Prepared(df, cfg, "submission", log=lambda *_: None, labeled=labeled)
    pred, _, cols = pipeline.fit_and_score(prep, best, summary["tuned"][best], log)

    out = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[prep.ev],
                        "isFraud": np.clip(pred, 0, 1)}).sort_values("TransactionID")
    path = os.path.join(args.results, "submission.csv")
    out.to_csv(path, index=False)
    note = {"model": best, "fit_rows": int(prep.fit.sum()), "scored_rows": int(len(out)), "features": len(cols),
            "complete": bool(cfg.sample_frac >= 1.0 and not shapes["synthetic"])}
    with open(os.path.join(args.results, "submission_info.json"), "w") as f:
        json.dump(note, f, indent=2)
    log(f"wrote {path}: {len(out):,} rows")
    if cfg.sample_frac < 1.0:
        log("this was a sample run, so the file covers only the sampled cards and cannot be submitted")
    if shapes["synthetic"]:
        log("synthetic data: this file only shows that the submission step works")


if __name__ == "__main__":
    main()
