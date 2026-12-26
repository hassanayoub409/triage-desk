"""Weighted average of two routers' probabilities.

TF-IDF matches exact words and word pairs it saw in training; the LSTM reads the
GloVe meaning of every word in order. They fail on different messages, so
averaging their probabilities beats either alone. The weight is chosen on the
validation split.
"""
import numpy as np

from .text import tokenize


class Ensemble:
    name = "LSTM + TF-IDF"

    def __init__(self, models, weights):
        labels = models[0].labels
        assert all(m.labels == labels for m in models), "models must share the label order"
        self.models, self.weights, self.labels = models, list(weights), list(labels)
        self.emb = _AnyVocab([m.emb for m in models])

    def predict_proba_tokens(self, token_lists):
        return sum(w * m.predict_proba_tokens(token_lists) for m, w in zip(self.models, self.weights))

    def predict_proba(self, sentences):
        return self.predict_proba_tokens([tokenize(s) for s in sentences])


class _AnyVocab:
    def __init__(self, vocabs):
        self._vocabs = vocabs

    def __contains__(self, word):
        return any(word in v for v in self._vocabs)


def best_weight(p_a, p_b, y, grid=np.linspace(0, 1, 21)):
    """Weight w for model A (1 - w for B) that maximises accuracy on (p_a, p_b, y)."""
    accs = [((w * p_a + (1 - w) * p_b).argmax(1) == y).mean() for w in grid]
    return float(grid[int(np.argmax(accs))])
