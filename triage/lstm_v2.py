"""Emojifier-V2 from the assignment: frozen GloVe embeddings -> 2 stacked LSTMs -> softmax.

The Keras functions (``sentences_to_indices``, ``pretrained_embedding_layer``,
``Emojify_V2``) follow the assignment's exercises; they are only needed to train.
One change: sentences are padded at the *front* (``pre_pad=True``). The assignment
pads at the end, so the last LSTM state is read after a tail of zero vectors;
with front padding it is read right after the last real word. (Keras masking
would be the alternative, but in Keras 3 the mask does not survive the Dropout
between the two LSTMs.)

``LSTMClassifier`` re-implements the forward pass in NumPy from the exported
weights, so the desktop app runs without TensorFlow.
"""
import numpy as np

from .softmax_v1 import softmax
from .text import tokenize


# ---- Assignment exercise 3 ------------------------------------------------
def sentences_to_indices(X, word_to_index, max_len, pre_pad=False):
    """Turn sentences into rows of word indices, zero-padded (unknown words are skipped)."""
    m = len(X)
    X_indices = np.zeros((m, max_len), dtype=np.int32)
    for i in range(m):
        sentence_words = tokenize(X[i])
        j = 0
        for w in sentence_words:
            if w in word_to_index and j < max_len:
                X_indices[i, j] = word_to_index[w]
                j = j + 1
        if pre_pad and j < max_len:
            X_indices[i] = np.roll(X_indices[i], max_len - j)
    return X_indices


# ---- Assignment exercise 4 ------------------------------------------------
def pretrained_embedding_layer(emb_matrix):
    """Frozen Keras Embedding initialised with GloVe. Row 0 is the padding vector."""
    from keras.layers import Embedding

    vocab_size, emb_dim = emb_matrix.shape
    embedding_layer = Embedding(vocab_size, emb_dim, trainable=False)
    embedding_layer.build((None,))
    embedding_layer.set_weights([emb_matrix])
    return embedding_layer


# ---- Assignment exercise 5 ------------------------------------------------
def Emojify_V2(input_shape, emb_matrix, n_classes, units=128, dropout=0.5):
    from keras.layers import LSTM, Activation, Dense, Dropout, Input
    from keras.models import Model

    sentence_indices = Input(shape=input_shape, dtype="int32")
    embeddings = pretrained_embedding_layer(emb_matrix)(sentence_indices)
    X = LSTM(units, return_sequences=True)(embeddings)
    X = Dropout(dropout)(X)
    X = LSTM(units, return_sequences=False)(X)
    X = Dropout(dropout)(X)
    X = Dense(n_classes)(X)
    X = Activation("softmax")(X)
    return Model(inputs=sentence_indices, outputs=X)


def export_weights(keras_model, path, labels, max_len):
    """Save the trainable weights in a TensorFlow-free .npz."""
    lstm1, lstm2 = [l for l in keras_model.layers if l.__class__.__name__ == "LSTM"]
    dense = [l for l in keras_model.layers if l.__class__.__name__ == "Dense"][0]
    k1, r1, b1 = lstm1.get_weights()
    k2, r2, b2 = lstm2.get_weights()
    Wd, bd = dense.get_weights()
    np.savez(path, k1=k1, r1=r1, b1=b1, k2=k2, r2=r2, b2=b2, Wd=Wd, bd=bd,
             labels=np.array(labels), max_len=np.array(max_len))


# ---- NumPy inference -----------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_forward(x, kernel, recurrent, bias):
    """One Keras-layout LSTM layer (gates i, f, c, o) over a batch x of shape (B, T, n_in).

    Returns the hidden state at every step, shape (B, T, units).
    """
    B, T, _ = x.shape
    units = recurrent.shape[0]
    h = np.zeros((B, units), np.float32)
    c = np.zeros((B, units), np.float32)
    xk = x @ kernel + bias  # input contribution for every step at once
    hs = np.empty((B, T, units), np.float32)
    for t in range(T):
        z = xk[:, t] + h @ recurrent
        i = _sigmoid(z[:, :units])
        f = _sigmoid(z[:, units:2 * units])
        g = np.tanh(z[:, 2 * units:3 * units])
        o = _sigmoid(z[:, 3 * units:])
        c = f * c + i * g
        h = o * np.tanh(c)
        hs[:, t] = h
    return hs


class LSTMClassifier:
    """Trained Emojifier-V2, evaluated in NumPy."""

    name = "Word-order aware (LSTM)"

    def __init__(self, weights, labels, emb, max_len):
        self.w = weights
        self.labels = list(labels)
        self.emb = emb
        self.max_len = max_len

    def _indices(self, token_lists):
        """Front-padded index matrix, identical to sentences_to_indices(pre_pad=True)."""
        X = np.zeros((len(token_lists), self.max_len), np.int32)
        for i, toks in enumerate(token_lists):
            ids = [self.emb.word_to_index[w] for w in toks if w in self.emb][:self.max_len]
            if ids:
                X[i, self.max_len - len(ids):] = ids
        return X

    def features(self, token_lists, batch_size=256, progress=None):
        """The second LSTM's last hidden state: a 128-number summary of each message."""
        out = []
        for s in range(0, len(token_lists), batch_size):
            x = self.emb.matrix[self._indices(token_lists[s:s + batch_size])]
            h1 = lstm_forward(x, self.w["k1"], self.w["r1"], self.w["b1"])
            out.append(lstm_forward(h1, self.w["k2"], self.w["r2"], self.w["b2"])[:, -1])
            if progress is not None:
                progress(min(s + batch_size, len(token_lists)), len(token_lists))
        return np.vstack(out)

    def predict_proba_tokens(self, token_lists):
        return softmax(self.features(token_lists) @ self.w["Wd"] + self.w["bd"])

    def predict_proba(self, sentences):
        return self.predict_proba_tokens([tokenize(s) for s in sentences])

    @classmethod
    def load(cls, path, emb):
        with np.load(path) as f:
            weights = {k: f[k].astype(np.float32) for k in f.files if k not in ("labels", "max_len")}
            labels = [str(x) for x in f["labels"]]
            max_len = int(f["max_len"])
        return cls(weights, labels, emb, max_len)
