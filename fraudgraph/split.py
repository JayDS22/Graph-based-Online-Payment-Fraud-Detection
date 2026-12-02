"""Time-based split with a label-delay gap.

The split is by time span: the earliest 70% for training, the next 15% for
validation, the last 15% for test. Chargebacks arrive late, so labels from the
last `gap_days` before an evaluation period are treated as not yet known.
"""
from dataclasses import dataclass

import numpy as np

DAY = 86400
TRAIN, VAL, TEST = 0, 1, 2


@dataclass
class Split:
    part: np.ndarray          # 0 train, 1 validation, 2 test
    fit: np.ndarray           # training rows whose labels are visible when validating
    label_limit: np.ndarray   # per row: latest timestamp whose label may be used as a feature
    train_end: float
    val_end: float
    gap: int

    def summary(self, t, y):
        out = {}
        for name, mask in (("train", self.part == TRAIN), ("train_labeled", self.fit),
                           ("validation", self.part == VAL), ("test", self.part == TEST)):
            out[name] = {
                "rows": int(mask.sum()),
                "fraud_rate": float(y[mask].mean()) if mask.any() else None,
                "days": float((t[mask].max() - t[mask].min()) / DAY) if mask.any() else 0.0,
            }
        return out


def temporal_split(t, cfg):
    t = np.asarray(t, dtype=np.int64)
    t0, t1 = t.min(), t.max()
    span = t1 - t0
    train_end = t0 + cfg.train_frac * span
    val_end = t0 + (cfg.train_frac + cfg.val_frac) * span
    part = np.where(t < train_end, TRAIN, np.where(t < val_end, VAL, TEST)).astype(np.int8)

    gap = cfg.gap_days * DAY
    fit = (part == TRAIN) & (t < train_end - gap)

    # A label can feed a feature only if it is older than the gap, both relative
    # to the row itself and relative to the start of the period being scored.
    period_cutoff = np.where(part == TEST, val_end - gap, train_end - gap)
    label_limit = np.minimum(t - gap, period_cutoff).astype(np.int64)
    return Split(part, fit, label_limit, float(train_end), float(val_end), int(gap))
