"""Time-based split with a label-delay gap, for three stages of the project.

The labeled period is cut by time span: the earliest 70% for training, the next
15% for validation, the last 15% for test. Chargebacks arrive late, so labels
from the last `gap_days` before an evaluation period are treated as unknown.

Stages
    validation  fit on training,              score the validation period
    test        fit on training + validation, score the test period
    submission  fit on every labeled row,     score Kaggle's unlabeled test file
"""
from dataclasses import dataclass

import numpy as np

DAY = 86400
TRAIN, VAL, TEST, UNLABELED = 0, 1, 2, 3
STAGES = ("validation", "test", "submission")


@dataclass
class Split:
    stage: str
    part: np.ndarray          # 0 train, 1 validation, 2 test, 3 unlabeled (Kaggle test file)
    fit: np.ndarray           # rows whose labels train the model at this stage
    history: np.ndarray       # every row before the evaluation period, labeled or not
    evaluate: np.ndarray      # rows scored at this stage
    label_limit: np.ndarray   # per row: latest timestamp whose label may feed a feature
    train_end: float
    val_end: float
    gap: int

    def summary(self, t, y):
        out = {}
        for name, mask in (("train", self.part == TRAIN), ("validation", self.part == VAL),
                           ("test", self.part == TEST), (f"fit rows ({self.stage} stage)", self.fit),
                           (f"scored rows ({self.stage} stage)", self.evaluate)):
            if not mask.any():
                continue
            labeled = y[mask] >= 0
            out[name] = {
                "rows": int(mask.sum()),
                "fraud_rate": float(y[mask][labeled].mean()) if labeled.any() else None,
                "days": float((t[mask].max() - t[mask].min()) / DAY),
            }
        return out


def temporal_split(t, cfg, stage="validation", labeled=None):
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    t = np.asarray(t, dtype=np.int64)
    labeled = np.ones(len(t), dtype=bool) if labeled is None else np.asarray(labeled, dtype=bool)
    t0, t1 = t[labeled].min(), t[labeled].max()
    span = t1 - t0
    train_end = t0 + cfg.train_frac * span
    val_end = t0 + (cfg.train_frac + cfg.val_frac) * span
    part = np.where(t < train_end, TRAIN, np.where(t < val_end, VAL, TEST)).astype(np.int8)
    part[~labeled] = UNLABELED

    if stage == "validation":
        history, evaluate, start = part == TRAIN, part == VAL, train_end
    elif stage == "test":
        history, evaluate, start = part <= VAL, part == TEST, val_end
    else:
        if labeled.all():
            raise ValueError("the submission stage needs unlabeled rows to score")
        history, evaluate, start = labeled, ~labeled, float(t[~labeled].min())

    gap = cfg.gap_days * DAY
    cutoff = start - gap
    fit = history & (t < cutoff)
    # A label can feed a feature only if it is older than the gap, both relative to
    # the row itself and relative to the start of the period being scored.
    label_limit = np.minimum(t - gap, int(np.ceil(cutoff)) - 1).astype(np.int64)
    return Split(stage, part, fit, history, evaluate, label_limit, float(train_end), float(val_end), int(gap))
