"""Banking77 (Casanueva et al., 2020): 13,083 real customer-support queries, 77 intents."""
import csv

import numpy as np

from .paths import DATA_DIR

BANKING77 = DATA_DIR / "banking77"
SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"


def read_split(name):
    """Return (texts, intents) for 'train' or 'test'."""
    with open(BANKING77 / f"{name}.csv", newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"].strip() for r in rows], [r["category"] for r in rows]


def stratified_split(labels, frac, seed=0):
    """Indices (keep, held_out) with ``frac`` of every class held out."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    keep, held = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        k = max(1, int(round(frac * len(idx))))
        held.extend(idx[:k]); keep.extend(idx[k:])
    return np.sort(keep), np.sort(held)


def per_class_subset(labels, n, seed=0):
    """Indices of at most ``n`` examples of every class (for learning curves)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out.extend(rng.permutation(idx)[:n])
    return np.sort(out)
