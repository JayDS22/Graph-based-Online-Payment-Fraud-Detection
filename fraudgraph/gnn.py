"""GraphSAGE on the bipartite transaction-entity graph, with neighbor sampling.

Computation graph for one target transaction (two hops):

    earlier transactions --(layer 1)--> entity used by the target --(layer 2)--> target

Sampling is time-respecting: for a target at time t, only transactions on the
same entity with time < t can be sampled. Under the standard protocol a sampled
neighbor also carries its fraud label, but only if that label was already known
(older than the label-delay limit). The target's own label is never an input.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from .features import KeyTimeline

try:
    from torch_geometric.nn import SAGEConv
    BACKEND = "torch_geometric"
except Exception:                      # keeps the pipeline running if PyG is not installed
    BACKEND = "plain_torch_fallback"

    class SAGEConv(nn.Module):
        """Mean-aggregator GraphSAGE layer for bipartite inputs (same maths as PyG's)."""

        def __init__(self, in_channels, out_channels):
            super().__init__()
            in_src, in_dst = in_channels
            self.lin_l = nn.Linear(in_src, out_channels)
            self.lin_r = nn.Linear(in_dst, out_channels, bias=False)

        def forward(self, x, edge_index):
            x_src, x_dst = x
            src, dst = edge_index
            agg = torch.zeros(x_dst.size(0), x_src.size(1), device=x_src.device)
            agg.index_add_(0, dst, x_src[src])
            deg = torch.zeros(x_dst.size(0), device=x_src.device)
            deg.index_add_(0, dst, torch.ones(dst.size(0), device=x_src.device))
            return self.lin_l(agg / deg.clamp(min=1).unsqueeze(1)) + self.lin_r(x_dst)


class EntityIndex:
    """Per entity type: transactions grouped by entity and ordered by time."""

    def __init__(self, code, t):
        tl = KeyTimeline(code, t)
        self.rows_sorted = tl.order
        self.start = tl.gs[tl.inv]                 # start of this row's entity block
        self.n_past = (tl.hi - tl.gs)[tl.inv]      # strictly earlier transactions on the entity
        self.valid = np.asarray(code) >= 0

    def sample(self, rows, k, rng):
        """For target rows that use this entity: which have history, and k sampled earlier rows each."""
        n_past = self.n_past[rows]
        has = n_past > 0
        r = rows[has]
        pick = (rng.random((len(r), k)) * n_past[has][:, None]).astype(np.int64)
        return has, self.rows_sorted[self.start[r][:, None] + pick]


def make_batch(rows, indexes, k, rng, t, y, label_limit, use_labels):
    """Sample the two-hop neighborhood of a batch of target transactions."""
    slot_target, slot_type, nb_rows, nb_slot = [], [], [], []
    offset = 0
    for type_id, index in enumerate(indexes):
        local = np.flatnonzero(index.valid[rows])
        if not len(local):
            continue
        has, nb = index.sample(rows[local], k, rng)
        slots = offset + np.arange(len(local))
        slot_target.append(local)
        slot_type.append(np.full(len(local), type_id))
        if has.any():
            nb_rows.append(nb.ravel())
            nb_slot.append(np.repeat(slots[has], k))
        offset += len(local)

    cat = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    slot_target, slot_type, nb_rows, nb_slot = map(cat, (slot_target, slot_type, nb_rows, nb_slot))
    batch = {"slot_target": slot_target, "slot_type": slot_type, "nb_rows": nb_rows, "nb_slot": nb_slot}
    if use_labels:
        lab = np.zeros((len(nb_rows), 2), dtype=np.float32)
        if len(nb_rows):
            target_row = rows[slot_target[nb_slot]]
            known = t[nb_rows] <= label_limit[target_row]
            lab[known & (y[nb_rows] == 1), 0] = 1.0
            lab[known & (y[nb_rows] == 0), 1] = 1.0
        batch["nb_label"] = lab
    return batch


class BipartiteSAGE(nn.Module):
    def __init__(self, in_dim, hidden, n_types, label_dim, dropout=0.2):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.type_embedding = nn.Embedding(max(n_types, 1), hidden)
        self.conv1 = SAGEConv((hidden + label_dim, hidden), hidden)   # earlier transactions -> entity
        self.conv2 = SAGEConv((hidden, hidden), hidden)               # entities -> target transaction
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x_target, x_nb, nb_label, nb_slot, slot_type, slot_target):
        h_target = self.encode(x_target)
        h_nb = self.encode(x_nb)
        if nb_label is not None:
            h_nb = torch.cat([h_nb, nb_label], dim=1)
        h_slot = self.type_embedding(slot_type)
        edge1 = torch.stack([torch.arange(h_nb.size(0), device=h_nb.device), nb_slot])
        h_slot = F.relu(self.conv1((h_nb, h_slot), edge1))
        edge2 = torch.stack([torch.arange(h_slot.size(0), device=h_slot.device), slot_target])
        h = F.relu(self.conv2((h_slot, h_target), edge2))
        return self.head(h).squeeze(-1)


def train_graphsage(x, y, t, entities, types, fit_rows, val_rows, label_limit, use_labels, cfg,
                    log=print, fixed_epochs=None):
    """Train with class-weighted loss.

    Validation stage (fixed_epochs=None): keep the epoch with the best PR AUC on `val_rows`.
    Later stages: train for exactly `fixed_epochs` and score `val_rows` once at the end,
    so the labels of the scored rows play no part in training or model selection.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    indexes = [EntityIndex(entities[name], t) for name in types]
    xt = torch.from_numpy(x).to(device)
    y = np.asarray(y)
    label_dim = 2 if use_labels else 0
    model = BipartiteSAGE(x.shape[1], cfg.gnn_hidden, len(types), label_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.gnn_lr, weight_decay=1e-5)
    pos = max(int(y[fit_rows].sum()), 1)
    pos_weight = torch.tensor((len(fit_rows) - pos) / pos, device=device, dtype=torch.float32)

    def run(rows, sampler_rng):
        b = make_batch(rows, indexes, cfg.gnn_fanout, sampler_rng, t, y, label_limit, use_labels)
        to = lambda a: torch.from_numpy(a).to(device)
        nb_label = to(b["nb_label"]) if use_labels else None
        return model(xt[to(rows)], xt[to(b["nb_rows"])], nb_label,
                     to(b["nb_slot"]), to(b["slot_type"]), to(b["slot_target"]))

    def predict(rows):
        model.eval()
        eval_rng = np.random.default_rng(cfg.seed + 1)
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 4 * cfg.gnn_batch):
                out.append(torch.sigmoid(run(rows[i:i + 4 * cfg.gnn_batch], eval_rng)).cpu().numpy())
        return np.concatenate(out)

    best = {"score": -1.0}
    n_epochs = fixed_epochs or cfg.gnn_epochs
    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = rng.permutation(fit_rows)
        total = 0.0
        for i in range(0, len(perm), cfg.gnn_batch):
            rows = perm[i:i + cfg.gnn_batch]
            loss = F.binary_cross_entropy_with_logits(
                run(rows, rng), torch.from_numpy(y[rows].astype(np.float32)).to(device),
                pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(rows)
        if fixed_epochs:
            log(f"    epoch {epoch}: loss {total / len(perm):.4f}")
            if epoch == n_epochs:
                best = {"score": None, "pred": predict(val_rows), "epoch": epoch}
            continue
        pred = predict(val_rows)
        score = float(average_precision_score(y[val_rows], pred))
        log(f"    epoch {epoch}: loss {total / len(perm):.4f}, validation PR AUC {score:.4f}")
        if score > best["score"]:
            best = {"score": score, "pred": pred, "epoch": epoch}
    info = {"backend": BACKEND, "device": str(device), "best_epoch": best["epoch"],
            "entity_types": list(types), "neighbor_labels": bool(use_labels),
            "fanout": cfg.gnn_fanout, "hidden": cfg.gnn_hidden}
    return best["pred"], info
