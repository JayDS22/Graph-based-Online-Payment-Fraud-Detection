"""Central configuration. Every number that changes a result lives here."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    data_dir: str = "/kaggle/input/ieee-fraud-detection"
    out_dir: str = "results"
    seed: int = 42
    sample_frac: float = 1.0      # below 1.0: development run on a deterministic sample of cards

    # Temporal split: fractions of the time span, not of the row count.
    train_frac: float = 0.70
    val_frac: float = 0.15
    gap_days: int = 30            # label-delay gap; rerun with 60 for the sensitivity check

    # Preprocessing
    max_missing: float = 0.90     # features above this missing rate are candidates to drop
    keep_missing_corr: float = 0.02   # ...unless their missingness itself correlates with fraud
    corr_threshold: float = 0.90  # V columns above this |correlation| share one representative
    corr_sample: int = 100_000

    # Entity graph
    max_entity_degree: int = 2000  # entities seen more often than this in training are dropped

    # Pattern discovery
    rule_min_fraud_support: float = 0.01   # a rule must cover at least 1% of fraud cases
    rule_min_lift: float = 1.5
    rule_max_antecedent: int = 3
    hdbscan_min_cluster_size: int = 15     # floor; the size used is max(floor, 0.5% of fraud cases)
    hdbscan_min_cluster_frac: float = 0.005

    # Tabular models
    optuna_trials: int = 10
    max_boost_rounds: int = 1500
    early_stopping: int = 75

    # GraphSAGE
    gnn_epochs: int = 8
    gnn_hidden: int = 128
    gnn_fanout: int = 10
    gnn_batch: int = 2048
    gnn_lr: float = 2e-3

    # Final evaluation
    n_boot: int = 300             # bootstrap resamples for confidence intervals
    shap_sample: int = 5_000      # scored rows used for SHAP attribution
    sensitivity_gap_days: int = 60

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "fast": dict(optuna_trials=3, max_boost_rounds=600, early_stopping=40, gnn_epochs=5, n_boot=100, shap_sample=2_000),
    "standard": dict(),
    "full": dict(optuna_trials=25, max_boost_rounds=3000, early_stopping=100, gnn_epochs=12, n_boot=1000),
}
