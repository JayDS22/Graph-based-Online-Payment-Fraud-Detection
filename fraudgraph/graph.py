"""Bipartite transaction-entity graph: construction, statistics and graph features.

One side of the graph is transactions. The other side is entities: cards
(the approximate user key), devices and purchaser email domains. A transaction
is linked to each entity it uses. Transactions are never linked to each other
directly, so a card used n times costs n edges, not n^2/2.
"""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .features import KeyTimeline, codes_of, delayed_label_stats

ENTITY_TYPES = ("card", "device", "email")


def _device_key(df):
    """Device fingerprint: device model plus OS, browser and screen resolution."""
    if "DeviceInfo" not in df.columns:
        return np.full(len(df), -1, dtype=np.int64)
    key = df["DeviceInfo"].astype("object")
    for c in ("id_30", "id_31", "id_33"):
        if c in df.columns:
            key = key.str.cat(df[c].astype("object").fillna("").astype(str), sep="|")
    return codes_of(key)


def build_entities(df, user_key, split, cfg):
    """Entity codes per transaction (-1 = no entity), with very common entities removed."""
    raw = {
        "card": np.asarray(user_key, dtype=np.int64).copy(),
        "device": _device_key(df),
        "email": codes_of(df["P_emaildomain"]) if "P_emaildomain" in df.columns
        else np.full(len(df), -1, dtype=np.int64),
    }
    train = split.history
    entities, removed = {}, {}
    for name, code in raw.items():
        seen = code[train & (code >= 0)]
        deg = np.bincount(seen, minlength=int(code.max()) + 2 if len(code) else 1)
        too_common = np.flatnonzero(deg > cfg.max_entity_degree)
        out = code.copy()
        out[np.isin(out, too_common)] = -1
        entities[name] = out
        removed[name] = {"entities_removed": int(len(too_common)),
                         "links_removed": int((code >= 0).sum() - (out >= 0).sum())}
    return entities, removed


def variant_types(protocol, devices):
    """Entity types present in a graph variant. The controlled protocol has no card nodes."""
    types = ["email"]
    if protocol == "standard":
        types.insert(0, "card")
    if devices:
        types.append("device")
    return types


def graph_stats(entities, types):
    """Node, edge and component counts for one graph variant (whole labeled period)."""
    n = len(next(iter(entities.values())))
    rows, cols, offset, per_type = [], [], n, {}
    for name in types:
        code = entities[name]
        has = code >= 0
        uniq, local = np.unique(code[has], return_inverse=True)
        per_type[name] = int(len(uniq))
        rows.append(np.flatnonzero(has))
        cols.append(offset + local)
        offset += len(uniq)
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    linked = np.zeros(n, dtype=bool)
    linked[r] = True
    adj = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(offset, offset))
    _, comp = connected_components(adj, directed=False)
    tx_per_comp = np.bincount(comp[:n][linked], minlength=comp.max() + 1) if linked.any() else np.zeros(1)
    return {
        "transaction_nodes": int(n),
        "transactions_with_a_link": int(linked.sum()),
        "entity_nodes": int(sum(per_type.values())),
        "entity_nodes_by_type": per_type,
        "nodes": int(n + sum(per_type.values())),
        "edges": int(len(r)),
        "components_with_2plus_transactions": int((tx_per_comp >= 2).sum()),
        "largest_component_transactions": int(tx_per_comp.max()),
    }


def past_degree(code, t):
    """Number of strictly earlier transactions on the same entity."""
    tl = KeyTimeline(code, t)
    return tl.unsort(tl.hi - tl.gs)


def past_cards_per_device(device, card):
    """Distinct cards already seen on the device before this transaction (rows are time-ordered)."""
    out = np.full(len(device), np.nan, dtype=np.float32)
    has = device >= 0
    d = pd.DataFrame({"dev": device[has], "card": card[has]})
    first = (~d.duplicated(["dev", "card"]) & (d["card"] >= 0)).astype(np.int64)
    out[has] = (first.groupby(d["dev"]).cumsum() - first).to_numpy(np.float32)
    return out


def past_component_size(entities, types):
    """Transactions already in this transaction's connected component, in time order.

    Union-find over entity nodes. For each transaction we read the size of the
    component(s) its entities belong to before the transaction is added.
    """
    n = len(entities[types[0]])
    cols, offset = [], 0
    for name in types:
        code = entities[name]
        cols.append(np.where(code >= 0, code + offset, -1).tolist())
        offset += int(code.max()) + 1 if len(code) else 0
    parent = list(range(offset))
    count = [0] * offset
    out = np.full(n, np.nan, dtype=np.float32)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for i in range(n):
        roots = {find(col[i]) for col in cols if col[i] >= 0}
        if not roots:
            continue
        out[i] = sum(count[r] for r in roots)
        head = roots.pop()
        for r in roots:
            parent[r] = head
            count[head] += count[r]
        count[head] += 1
    return out


def build_graph_features(entities, t, y, split, prior):
    """Graph features for every variant. Returns (table, {(protocol, devices): columns})."""
    feats = {}
    y = np.maximum(np.asarray(y), 0)
    for name in ENTITY_TYPES:
        feats[f"g_{name}_degree"] = past_degree(entities[name], t)
        _, _, rate = delayed_label_stats(entities[name], t, y, split.label_limit, prior)
        feats[f"g_{name}_fraud_rate"] = rate
    feats["g_cards_per_device"] = past_cards_per_device(entities["device"], entities["card"])

    columns = {}
    for protocol in ("standard", "controlled"):
        for devices in (True, False):
            types = variant_types(protocol, devices)
            tag = f"g_component_{'card_' if protocol == 'standard' else ''}{'dev' if devices else 'nodev'}"
            feats[tag] = past_component_size(entities, types)
            cols = [f"g_{name}_degree" for name in types] + [tag]
            if protocol == "standard":
                cols += [f"g_{name}_fraud_rate" for name in types]
                if devices:
                    cols.append("g_cards_per_device")
            columns[(protocol, devices)] = cols
    return pd.DataFrame(feats), columns
