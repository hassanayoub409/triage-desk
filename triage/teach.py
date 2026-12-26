"""Teach the router a new intent from a few examples (transfer learning).

The trained LSTM (Emojifier-V2) already turns any message into a 128-number
summary that captures word meaning *and* order. To add an intent we freeze the
LSTM, keep its softmax layer, add one row for each new intent, and fine-tune
only that layer on the Banking77 training messages plus the new examples. The
new examples are repeated so the new intent weighs as much as an average
Banking77 intent. Computing the summaries of the 10,003 training messages takes
~15 s once; each retraining then takes a couple of seconds.

(The first version of this taught the word-average model instead; on hand-written
paraphrases it routed 1-2 of 6 to the new intent, this routes 4 of 6.)
"""
import numpy as np

from . import queues
from .data import read_split
from .lstm_v2 import LSTMClassifier
from .softmax_v1 import train_softmax
from .text import tokenize


class Teacher:
    def __init__(self, base):
        self.base = base  # a trained LSTMClassifier
        self._cache = None

    def _training_set(self, progress=None):
        if self._cache is None:
            texts, intents = read_split("train")
            lid = {l: i for i, l in enumerate(self.base.labels)}
            F = self.base.features([tokenize(t) for t in texts], progress=progress)
            self._cache = (F, np.array([lid[l] for l in intents]))
        return self._cache

    def teach(self, new_intents, epochs=40, lr=0.003, progress=None, seed=0):
        """``new_intents``: {intent_name: (queue_name, [example sentences])}.

        Returns an LSTMClassifier covering the 77 intents plus the new ones.
        ``progress(done, total, stage)`` is called while it works.
        """
        report = (lambda stage: (lambda i, n: progress(i, n, stage))) if progress else (lambda _: None)
        F, y = self._training_set(report("Reading the training messages (once)"))
        labels = list(self.base.labels)
        per_class = int(np.bincount(y).mean())
        extra_F, extra_y = [], []
        for name, (queue, examples) in new_intents.items():
            queues.register(name, queue)
            k = len(labels)
            labels.append(name)
            f = self.base.features([tokenize(e) for e in examples])
            reps = int(np.ceil(per_class / len(examples)))
            extra_F.append(np.repeat(f, reps, axis=0))
            extra_y.append(np.full(len(f) * reps, k))

        rng = np.random.default_rng(seed)
        n_new, units = len(labels) - len(self.base.labels), F.shape[1]
        W = np.vstack([self.base.w["Wd"].T, rng.standard_normal((n_new, units)) / np.sqrt(units)])
        b = np.concatenate([self.base.w["bd"], np.full(n_new, float(np.mean(self.base.w["bd"])))])
        W, b = train_softmax(np.vstack([F, *extra_F]), np.concatenate([y, *extra_y]), len(labels),
                             epochs=epochs, lr=lr, l2=0.0, batch_size=256, seed=seed, W=W, b=b,
                             progress=report("Retraining the output layer"))
        weights = dict(self.base.w, Wd=np.asarray(W).T.astype(np.float32),
                       bd=np.asarray(b).astype(np.float32))
        return LSTMClassifier(weights, labels, self.base.emb, self.base.max_len)
