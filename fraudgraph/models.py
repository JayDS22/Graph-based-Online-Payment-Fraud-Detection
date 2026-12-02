"""Tabular models: logistic regression, XGBoost, LightGBM, Isolation Forest.

Each `tune_*` function runs an Optuna study that maximises PR AUC on the
validation period and returns (validation predictions, best parameters).
The test period is never touched here.
"""
import os
import warnings

import numpy as np
import optuna
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
THREADS = os.cpu_count() or 2


def evaluate(y, p, amount, fpr=0.01):
    """PR AUC, ROC AUC, recall at a fixed false positive rate, and amount-weighted recall."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    threshold = np.quantile(p[y == 0], 1 - fpr)
    flagged = p > threshold
    fraud = y == 1
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_1pct_fpr": float(flagged[fraud].mean()),
        "fraud_amount_caught_at_1pct_fpr": float(amount[fraud & flagged].sum() / amount[fraud].sum()),
    }


def _study(objective, n_trials, seed):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study


def _pos_weight(y):
    pos = max(int(y.sum()), 1)
    return float((len(y) - pos) / pos)


# ----------------------------------------------------------------------------- logistic regression
def tune_logreg(x_fit, y_fit, x_val, y_val, cfg):
    best = {}

    def objective(trial):
        c = trial.suggest_float("C", 1e-3, 10, log=True)
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=300)
        model.fit(x_fit, y_fit)
        pred = model.predict_proba(x_val)[:, 1]
        score = average_precision_score(y_val, pred)
        if score > best.get("score", -1):
            best.update(score=score, pred=pred)
        return score

    study = _study(objective, min(cfg.optuna_trials, 4), cfg.seed)
    return best["pred"], study.best_params


# ----------------------------------------------------------------------------- XGBoost
def _xgb_params(params, y_fit, cfg, gpu):
    import xgboost as xgb
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
             seed=cfg.seed, nthread=THREADS, scale_pos_weight=_pos_weight(y_fit), verbosity=0)
    p.update(params)
    if gpu:
        if int(xgb.__version__.split(".")[0]) >= 2:
            p["device"] = "cuda"
        else:
            p["tree_method"] = "gpu_hist"
    return p


def fit_xgb(x_fit, y_fit, x_val, y_val, params, cfg, gpu=False):
    import xgboost as xgb
    dfit = xgb.DMatrix(x_fit, label=y_fit)
    dval = xgb.DMatrix(x_val, label=y_val)
    booster = xgb.train(_xgb_params(params, y_fit, cfg, gpu), dfit, cfg.max_boost_rounds,
                        evals=[(dval, "val")], early_stopping_rounds=cfg.early_stopping,
                        verbose_eval=False)
    pred = booster.predict(dval, iteration_range=(0, booster.best_iteration + 1))
    return pred, int(booster.best_iteration + 1)


def tune_xgb(x_fit, y_fit, x_val, y_val, cfg, gpu=False):
    best = {}

    def objective(trial):
        params = {
            "eta": trial.suggest_float("eta", 0.03, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "lambda": trial.suggest_float("lambda", 1e-2, 10, log=True),
        }
        pred, rounds = fit_xgb(x_fit, y_fit, x_val, y_val, params, cfg, gpu)
        score = average_precision_score(y_val, pred)
        if score > best.get("score", -1):
            best.update(score=score, pred=pred, rounds=rounds)
        return score

    study = _study(objective, cfg.optuna_trials, cfg.seed)
    return best["pred"], dict(study.best_params, rounds=best["rounds"])


# ----------------------------------------------------------------------------- LightGBM
def fit_lgbm(x_fit, y_fit, x_val, y_val, params, cfg, weight_classes=True):
    import lightgbm as lgb
    p = dict(objective="binary", metric="average_precision", verbosity=-1, seed=cfg.seed,
             num_threads=THREADS, bagging_freq=1)
    if weight_classes:
        p["scale_pos_weight"] = _pos_weight(y_fit)
    p.update({k: v for k, v in params.items() if k != "rounds"})
    booster = lgb.train(p, lgb.Dataset(x_fit, label=y_fit), num_boost_round=cfg.max_boost_rounds,
                        valid_sets=[lgb.Dataset(x_val, label=y_val)],
                        callbacks=[lgb.early_stopping(cfg.early_stopping, verbose=False)])
    rounds = int(booster.best_iteration or cfg.max_boost_rounds)
    return booster.predict(x_val, num_iteration=rounds), rounds


def tune_lgbm(x_fit, y_fit, x_val, y_val, cfg):
    best = {}

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True),
        }
        pred, rounds = fit_lgbm(x_fit, y_fit, x_val, y_val, params, cfg)
        score = average_precision_score(y_val, pred)
        if score > best.get("score", -1):
            best.update(score=score, pred=pred, rounds=rounds)
        return score

    study = _study(objective, cfg.optuna_trials, cfg.seed)
    return best["pred"], dict(study.best_params, rounds=best["rounds"])


def final_lgbm(x_fit, y_fit, params, cfg, weight_classes=True):
    """Refit with the tuned settings and the tuned number of rounds. No validation data involved."""
    import lightgbm as lgb
    p = dict(objective="binary", verbosity=-1, seed=cfg.seed, num_threads=THREADS, bagging_freq=1)
    if weight_classes:
        p["scale_pos_weight"] = _pos_weight(y_fit)
    p.update({k: v for k, v in params.items() if k not in ("rounds", "reused")})
    return lgb.train(p, lgb.Dataset(x_fit, label=y_fit), num_boost_round=int(params["rounds"]))


def final_xgb(x_fit, y_fit, x_eval, params, cfg, gpu=False):
    import xgboost as xgb
    p = _xgb_params({k: v for k, v in params.items() if k != "rounds"}, y_fit, cfg, gpu)
    booster = xgb.train(p, xgb.DMatrix(x_fit, label=y_fit), int(params["rounds"]), verbose_eval=False)
    return booster.predict(xgb.DMatrix(x_eval))


def final_logreg(x_fit, y_fit, x_eval, params):
    model = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=300)
    return model.fit(x_fit, y_fit).predict_proba(x_eval)[:, 1]


def final_iforest(x_history, x_eval, params, cfg):
    model = IsolationForest(n_estimators=200, max_samples=params["max_samples"],
                            max_features=params["max_features"], random_state=cfg.seed, n_jobs=THREADS)
    return -model.fit(x_history).score_samples(x_eval)


# ----------------------------------------------------------------------------- Isolation Forest
def tune_iforest(x_train, x_val, y_val, cfg):
    """Unsupervised: fitted on all training-period rows, labels used only to pick settings."""
    best = {}

    def objective(trial):
        model = IsolationForest(
            n_estimators=200,
            max_samples=trial.suggest_categorical("max_samples", [256, 1024, 4096]),
            max_features=trial.suggest_categorical("max_features", [0.5, 0.75, 1.0]),
            random_state=cfg.seed, n_jobs=THREADS)
        model.fit(x_train)
        pred = -model.score_samples(x_val)
        score = average_precision_score(y_val, pred)
        if score > best.get("score", -1):
            best.update(score=score, pred=pred)
        return score

    study = _study(objective, min(cfg.optuna_trials, 4), cfg.seed)
    return best["pred"], study.best_params


# ----------------------------------------------------------------------------- imbalance side experiment
def imbalance_experiment(x_fit, y_fit, x_val, y_val, x_fit_dense, x_val_dense, cat_idx, params, cfg):
    """LightGBM only: class weighting vs SMOTE-NC vs undersampling with probability correction.

    x_fit / x_val keep missing values (LightGBM handles them). The *_dense copies
    are imputed, which SMOTE-NC needs. Ranking metrics show whether the method
    changes detection; the Brier score shows what it does to the probabilities.
    """
    from imblearn.over_sampling import SMOTE, SMOTENC

    rng = np.random.default_rng(cfg.seed)
    rows = []

    def record(name, pred, note=""):
        rows.append({"method": name, "pr_auc": float(average_precision_score(y_val, pred)),
                     "roc_auc": float(roc_auc_score(y_val, pred)),
                     "brier": float(brier_score_loss(y_val, np.clip(pred, 0, 1))), "note": note})

    pred, _ = fit_lgbm(x_fit, y_fit, x_val, y_val, params, cfg, weight_classes=True)
    record("class weighting", pred)

    pos = np.flatnonzero(y_fit == 1)
    neg = np.flatnonzero(y_fit == 0)

    # Random undersampling to one fraud per five legitimate rows, then the
    # Dal Pozzolo et al. correction: p = beta * ps / (beta * ps - ps + 1).
    beta = min(1.0, 5 * len(pos) / max(len(neg), 1))
    keep = np.sort(np.concatenate([pos, rng.choice(neg, int(round(beta * len(neg))), replace=False)]))
    raw, _ = fit_lgbm(x_fit[keep], y_fit[keep], x_val, y_val, params, cfg, weight_classes=False)
    record("undersampling, uncorrected", raw, f"beta={beta:.4f}")
    record("undersampling + probability correction", beta * raw / (beta * raw - raw + 1), f"beta={beta:.4f}")

    # SMOTE-NC is quadratic in the minority size and needs dense input, so the
    # majority class is capped before oversampling. The cap is reported.
    cap = min(len(neg), 200_000)
    sub = np.sort(np.concatenate([pos, rng.choice(neg, cap, replace=False)]))
    ratio = max(0.25, len(pos) / cap + 1e-6)
    k = max(1, min(5, len(pos) - 1))
    ratio = min(ratio, 1.0)
    if len(cat_idx):
        sm = SMOTENC(categorical_features=list(cat_idx), sampling_strategy=ratio,
                     k_neighbors=k, random_state=cfg.seed)
    else:
        sm = SMOTE(sampling_strategy=ratio, k_neighbors=k, random_state=cfg.seed)
    xs, ys = sm.fit_resample(x_fit_dense[sub], y_fit[sub])
    pred, _ = fit_lgbm(xs, ys, x_val_dense, y_val, params, cfg, weight_classes=False)
    record("SMOTE-NC", pred, f"majority capped at {cap}, minority raised to {ratio:.2f} of it")
    return rows
