# Graph-Based Fraud Detection in Online Payment Transactions

[![pipeline](https://github.com/JayDS22/Graph-based-Online-Payment-Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/JayDS22/Graph-based-Online-Payment-Fraud-Detection/actions/workflows/ci.yml)

Data Mining course project, M.S. in Computer Science.

The project asks one question about the IEEE-CIS Fraud Detection dataset: do
graph methods still help once label leakage is controlled? In this dataset a
fraud label is copied from a reported chargeback to later transactions of the
same user, so a model can score well by learning the labeling rule. Every model
here is therefore evaluated under two protocols on a time-based split.

## Try it in three minutes

```
pip install -r requirements.txt
python demo.py
```

`demo.py` generates synthetic data with the IEEE-CIS column layout, runs every
stage and opens an HTML dashboard. The demo shows that the pipeline works. Its
scores are not fraud-detection results, and the dashboard says so at the top.

## Run it on the real data

On Kaggle: import `notebooks/kaggle_run.ipynb`, add the "IEEE-CIS Fraud
Detection" competition data, turn the internet on, pick a GPU, and choose
Save & Run All. The notebook contains the whole repository.

Locally, with the competition files in a folder:

```
python run_all.py --data-dir path/to/ieee-fraud-detection --preset standard
python make_submission.py --data-dir path/to/ieee-fraud-detection --results results
```

| Option | Meaning |
| --- | --- |
| `--preset fast / standard / full` | 3, 10 or 25 Optuna trials; 100, 300 or 1,000 bootstrap resamples |
| `--sample-frac 0.25` | development run on a deterministic quarter of the cards, labeled as a sample |
| `--gap-days 30` | label-delay gap; a 60-day rerun of the tree models is part of every run |
| `--skip-gnn`, `--skip-imbalance`, `--skip-final` | leave out GraphSAGE, the imbalance experiment, or the test stage |

Status: the code is complete and tested on synthetic data. It has not yet been
run on the real dataset, so this repository contains no real results.

## Pipeline

```mermaid
flowchart LR
  A[Load and join tables] --> B[Time split and label gap]
  B --> C[Past-only features]
  C --> D[Bipartite graph]
  C --> E[Rules and clusters]
  D --> F[Validation: tune models under both protocols]
  F --> G[Test: refit with tuned settings, score once]
  G --> H[Intervals, McNemar, SHAP, errors]
  G --> I[60-day gap rerun]
  H --> J[Dashboard and report tables]
  I --> J
  F --> K[Kaggle submission file]
```

| Stage | Code | Main outputs in `results/` |
| --- | --- | --- |
| Data join, exploratory summary, leakage audit | `fraudgraph/data.py`, `fraudgraph/eda.py` | `eda_summary.md` |
| Temporal split with label-delay gap, three stages | `fraudgraph/split.py` | split tables in `summary.json` |
| Preprocessing and past-only features | `fraudgraph/features.py` | feature groups in `summary.json` |
| Class association rules and fraud clustering | `fraudgraph/patterns.py` | `fraud_rules.csv`, `fraud_clusters.csv` |
| Logistic regression, XGBoost, LightGBM, Isolation Forest, imbalance experiment | `fraudgraph/models.py` | `model_results.csv`, `imbalance_experiment.csv` |
| Bipartite graph and graph features | `fraudgraph/graph.py` | graph statistics in `summary.json` |
| GraphSAGE with time-respecting neighbor sampling | `fraudgraph/gnn.py` | `model_results.csv` |
| Test stage, bootstrap intervals, McNemar, SHAP, error analysis, cases | `fraudgraph/pipeline.py`, `fraudgraph/analysis.py` | `test_predictions.npz`, `shap_importance_*.csv` |
| Report tables and dashboard | `fraudgraph/report.py`, `fraudgraph/dashboard.py` | `report_tables.md`, `dashboard.html` |
| Kaggle submission | `make_submission.py` | `submission.csv` |
| Correctness and leak tests | `tests/` | `tests/TEST_RESULTS.md` |

## Evaluation design

- Split by time span: earliest 70% train, next 15% validation, last 15% test.
- Label-delay gap of 30 days. Labels from the last 30 days before an evaluation
  period are hidden. Rows in the gap stay in the data as unlabeled inputs to
  aggregates and to the graph.
- Standard protocol: all features, including user-key aggregates, card nodes and
  delayed label features.
- Leakage-controlled protocol: no user-key aggregates, no card nodes, and no
  feature built from the labels of other transactions.
- Tuning happens on the validation period only. The test stage refits each model
  on training plus validation with the tuned settings, the tuned number of
  boosting rounds or epochs, and scores the test period once.
- Metrics: PR AUC, ROC AUC, recall at a 1% false positive rate, and the share of
  fraud amount caught at that threshold. Test scores carry 95% bootstrap
  intervals. Graph models are compared with LightGBM by paired bootstrap, and the
  two best models per protocol by McNemar's test.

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
  domains, not addresses). Entities seen more than 2,000 times before the
  evaluation period are removed, which drops the large free email providers and
  generic device strings. Billing region is not used as an entity.
- **Graph features are past-only too.** Entity degree, component size (union-find
  in time order) and distinct cards per device count earlier transactions only.
- **GraphSAGE.** Two layers of PyTorch Geometric `SAGEConv` over a sampled
  two-hop neighborhood: earlier transactions -> entity -> target. Only earlier
  transactions can be sampled. Under the standard protocol a sampled neighbor
  carries its label if that label was already known.
- **SHAP.** LightGBM's exact TreeSHAP on a sample of test rows, for the best
  LightGBM-family model under each protocol. Attribution is summed by feature
  group to show how much a model leans on user-key and label history.
- **Tuning.** Optuna maximises validation PR AUC. LightGBM with graph features
  reuses the tuned LightGBM parameters of the same protocol, so the comparison
  isolates the effect of the added features.
- **Imbalance side experiment.** LightGBM only. SMOTE-NC needs dense input and
  scales poorly, so the majority class is capped at 200,000 rows for that arm.
- **Kaggle submission.** The test file is appended after the labeled rows and
  goes through the same feature code, so its features also read only the past.

## Known limitations

- The controlled protocol reduces label leakage but may not remove it, because
  labels were assigned retroactively by the data providers. Raw card fields
  (card1 to card6) stay in both protocols, as defined in the proposal.
- The 30-day gap is an assumption; the dataset does not record chargeback dates.
- The label cutoff is static: a scored row sees no label newer than 30 days
  before its evaluation period starts. A live system would keep receiving labels,
  so this is the conservative reading of the delay.
- Fairness is checked only across the attributes the anonymized data offers
  (product, device type, card type).

## Tests and continuous integration

Recorded outcomes are in `tests/TEST_RESULTS.md`. Regenerate the file with
`python tests/run_tests.py`.

```
python tests/test_no_future.py          # each past-only routine vs a brute-force loop
python tests/test_patterns.py           # planted rule and planted clusters are recovered
python tests/test_analysis.py           # bootstrap, McNemar, attribution groups, dashboard builder
python tests/test_label_permutation.py  # shuffled labels must not be predictable
```

GitHub Actions (`.github/workflows/ci.yml`) runs these tests, the synthetic
end-to-end demo and the submission step on every push, and uploads the demo
dashboard as a build artifact.

`tests/make_synthetic.py` produces synthetic data for testing the code. Scores
on it are meaningless and are not project results.

## Data

IEEE Computational Intelligence Society and Vesta Corporation, "IEEE-CIS Fraud
Detection", Kaggle, 2019. https://www.kaggle.com/c/ieee-fraud-detection
The data is used under the competition rules and is not redistributed here. Do
not commit `results/` from a real-data run: its files contain row-level values.
