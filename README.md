# Graph-Based Fraud Detection in Online Payment Transactions

Data Mining course project, M.S. in Computer Science.

The project asks one question about the IEEE-CIS Fraud Detection dataset: do
graph methods still help once label leakage is controlled? In this dataset a
fraud label is copied from a reported chargeback to later transactions of the
same user, so a model can score well by learning the labeling rule. Every model
here is therefore evaluated under two protocols on a time-based split.

## Status

Done (proposal weeks 1 to 10, plus the validation comparison table):

| Stage | Code | Output |
| --- | --- | --- |
| Data join, exploratory summary, leakage audit | `fraudgraph/data.py`, `fraudgraph/eda.py` | `results/eda_summary.md` |
| Temporal split with label-delay gap | `fraudgraph/split.py` | split table in `eda_summary.md` |
| Preprocessing and past-only feature engineering | `fraudgraph/features.py` | feature groups in `summary.json` |
| Class association rules (FP-Growth) and fraud clustering (HDBSCAN) | `fraudgraph/patterns.py` | `fraud_rules.csv`, `fraud_clusters.csv` |
| Logistic regression, XGBoost, LightGBM, Isolation Forest, imbalance side experiment | `fraudgraph/models.py` | `model_results.csv`, `imbalance_experiment.csv` |
| Bipartite graph, graph features, LightGBM with graph features | `fraudgraph/graph.py` | graph statistics in `summary.json` |
| GraphSAGE with time-respecting neighbor sampling | `fraudgraph/gnn.py` | `model_results.csv` |
| Correctness and leak tests | `tests/` | `tests/TEST_RESULTS.md` |

Remaining (weeks 11 to 14): test-set evaluation with bootstrap confidence
intervals and McNemar's test, the 60-day gap rerun (`--gap-days 60`), the Kaggle
late submission, SHAP and error analysis, final report. The test period is split
off in `split.py` and is not scored anywhere in this code yet.

## How to run

On Kaggle: add the "IEEE-CIS Fraud Detection" competition data to a notebook,
turn the internet on, pick a GPU, and run `notebooks/kaggle_run.ipynb`.

Locally:

```
pip install -r requirements.txt
python run_all.py --data-dir path/to/ieee-fraud-detection --preset fast
```

Add `--sample-frac 0.25` for a development run on a deterministic quarter of the
cards. Whole cards are sampled, so each user's history stays intact, and the
output is labeled as a sample run.

Presets: `fast` (3 Optuna trials, 5 GraphSAGE epochs), `standard` (10 trials,
8 epochs), `full` (25 trials, 12 epochs). Everything is written to `results/`;
`results/report_tables.md` holds the tables used in the progress report.

## Evaluation design

- Split by time span: earliest 70% train, next 15% validation, last 15% test.
- Label-delay gap of 30 days. Training labels from the last 30 days before the
  validation period are hidden. Rows in the gap stay in the data as unlabeled
  inputs to aggregates and to the graph.
- Standard protocol: all features, including user-key aggregates, card nodes and
  delayed label features.
- Leakage-controlled protocol: no user-key aggregates, no card nodes, and no
  feature built from the labels of other transactions.
- Metrics: PR AUC, ROC AUC, recall at a 1% false positive rate, and the share of
  fraud amount caught at that threshold.

## Design decisions worth knowing

- **User key.** There is no customer ID. The key is card1 + addr1 + estimated
  card start day (transaction day minus D1). It only groups rows inside the
  anonymized dataset and is never linked to outside data.
- **Past-only features.** A feature for a transaction reads only strictly
  earlier rows. `tests/test_no_future.py` checks each vectorised routine against
  a brute-force loop.
- **Label features.** A label can be used as a feature only if it is older than
  the gap, relative to the row and to the start of the period being scored.
- **Graph.** Bipartite: transactions on one side, entities on the other. Card
  nodes are the user key, device nodes are DeviceInfo plus OS, browser and
  screen resolution, email nodes are the purchaser email domain (the dataset has
  domains, not addresses). Entities seen more than 2,000 times in training are
  removed, which drops the large free email providers and generic device
  strings. Billing region is not used as an entity.
- **Graph features are past-only too.** Entity degree, component size (union-find
  in time order) and distinct cards per device count earlier transactions only.
- **GraphSAGE.** Two layers of PyTorch Geometric `SAGEConv` over a sampled
  two-hop neighborhood: earlier transactions -> entity -> target. Only earlier
  transactions can be sampled. Under the standard protocol a sampled neighbor
  carries its label if that label was already known.
- **Tuning.** Optuna maximises validation PR AUC. LightGBM with graph features
  reuses the tuned LightGBM parameters of the same protocol, so the comparison
  isolates the effect of the added features. Early stopping and tuning both use
  the validation period, so validation scores are optimistic; the untouched test
  period is what the final report will use.
- **Imbalance side experiment.** LightGBM only. SMOTE-NC needs dense input and
  scales poorly, so the majority class is capped at 200,000 rows for that arm.

## Known limitations

- The controlled protocol reduces label leakage but may not remove it, because
  labels were assigned retroactively by the data providers. Raw card fields
  (card1 to card6) stay in both protocols, as defined in the proposal.
- The 30-day gap is an assumption; the dataset does not record chargeback dates.
- Very common entities are identified from training-period counts.
- The label cutoff is static: a validation row sees no label newer than 30 days
  before the validation period starts. A live system would keep receiving labels,
  so this is the conservative reading of the delay.

## Tests

Recorded outcomes are in `tests/TEST_RESULTS.md`: 11 unit tests, the shuffled-label
leak check and two end-to-end smoke runs, on two library stacks. Regenerate the
file with `python tests/run_tests.py`.

```
python tests/test_no_future.py          # each past-only routine vs a brute-force loop
python tests/test_patterns.py           # planted rule and planted clusters are recovered
python tests/test_label_permutation.py  # shuffled labels must not be predictable
python tests/make_synthetic.py --out /tmp/synthetic_ieee   # schema-compatible fake data
python run_all.py --data-dir /tmp/synthetic_ieee --preset fast
```

`tests/make_synthetic.py` produces synthetic data for testing the code. Scores
on it are meaningless and are not project results.

## Data

IEEE Computational Intelligence Society and Vesta Corporation, "IEEE-CIS Fraud
Detection", Kaggle, 2019. https://www.kaggle.com/c/ieee-fraud-detection
The data is used under the competition rules and is not redistributed here.
