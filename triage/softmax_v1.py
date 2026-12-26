"""Emojifier-V1 from the assignment: average the word vectors, then a softmax layer.

``sentence_to_avg`` and ``model`` follow the assignment's exercises line by line.
The original per-example SGD loop takes hours on 10,000 sentences x 77 classes,
so ``train_softmax`` trains the *same* model (same input, same parameters, same
cross-entropy) with vectorised mini-batch Adam and a small L2 penalty. It finishes
in seconds, which is what lets the app learn a new intent live.
"""
import numpy as np

from .text import tokenize


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def convert_to_one_hot(Y, C):
    return np.eye(C)[np.asarray(Y).reshape(-1)]


# ---- Assignment exercise 1 ------------------------------------------------
def sentence_to_avg(sentence, word_to_vec_map):
    """Average the GloVe vectors of the words in ``sentence`` (unknown words are skipped)."""
    any_word = next(iter(word_to_vec_map.keys()))
    words = tokenize(sentence)
    avg = np.zeros(np.asarray(word_to_vec_map[any_word]).shape)
    count = 0
    for w in words:
        if w in word_to_vec_map:
            avg += word_to_vec_map[w]
            count += 1
    if count > 0:
        avg = avg / count
    return avg


# ---- Assignment exercise 2 (kept for reference; see train_softmax) --------
def model(X, Y, word_to_vec_map, learning_rate=0.01, num_iterations=400):
    any_word = next(iter(word_to_vec_map.keys()))
    m = Y.shape[0]
    n_y = len(np.unique(Y))
    n_h = np.asarray(word_to_vec_map[any_word]).shape[0]

    W = np.random.randn(n_y, n_h) / np.sqrt(n_h)
    b = np.zeros((n_y,))
    Y_oh = convert_to_one_hot(Y, C=n_y)

    for _ in range(num_iterations):
        cost = 0
        dW = 0
        db = 0
        for i in range(m):
            avg = sentence_to_avg(X[i], word_to_vec_map)
            z = np.dot(W, avg) + b
            a = softmax(z)
            cost += -np.sum(Y_oh[i] * np.log(a))

            dz = a - Y_oh[i]
            dW += np.dot(dz.reshape(n_y, 1), avg.reshape(1, n_h))
            db += dz

            W = W - learning_rate * dW
            b = b - learning_rate * db
    pred = np.argmax(np.stack([sentence_to_avg(x, word_to_vec_map) for x in X]) @ W.T + b, axis=1)
    return pred, W, b


# ---- Fast trainer and inference ------------------------------------------
def sentences_to_avgs(sentences, emb):
    return np.stack([sentence_to_avg(s, emb.word_to_vec_map) for s in sentences]).astype(np.float32)


def train_softmax(A, y, n_classes, epochs=300, lr=0.01, l2=1e-4, batch_size=256,
                  seed=0, W=None, b=None, progress=None):
    """Mini-batch Adam on softmax(W @ avg + b). ``A`` holds the precomputed averages."""
    rng = np.random.default_rng(seed)
    m, n_h = A.shape
    if W is None:
        W = rng.standard_normal((n_classes, n_h)) / np.sqrt(n_h)
        b = np.zeros(n_classes)
    Y_oh = convert_to_one_hot(y, n_classes)
    mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
    for epoch in range(epochs):
        order = rng.permutation(m)
        for start in range(0, m, batch_size):
            idx = order[start:start + batch_size]
            a = softmax(A[idx] @ W.T + b)
            dz = (a - Y_oh[idx]) / len(idx)
            dW = dz.T @ A[idx] + l2 * W
            db = dz.sum(axis=0)
            step += 1
            for p, g, mo, ve in ((W, dW, mW, vW), (b, db, mb, vb)):
                mo *= beta1; mo += (1 - beta1) * g
                ve *= beta2; ve += (1 - beta2) * g * g
                p -= lr * (mo / (1 - beta1 ** step)) / (np.sqrt(ve / (1 - beta2 ** step)) + eps)
        if progress is not None and (epoch % 10 == 0 or epoch == epochs - 1):
            progress(epoch + 1, epochs)
    return W, b


class SoftmaxClassifier:
    """Trained Emojifier-V1 ready for prediction."""

    name = "Word-meaning average"

    def __init__(self, W, b, labels, emb):
        self.W, self.b, self.labels, self.emb = W, b, list(labels), emb

    def predict_proba_tokens(self, token_lists):
        """Probabilities for sentences already tokenised (lists of in-vocabulary words)."""
        A = np.zeros((len(token_lists), self.emb.dim), np.float32)
        for i, toks in enumerate(token_lists):
            ids = [self.emb.word_to_index[w] for w in toks if w in self.emb]
            if ids:
                A[i] = self.emb.matrix[ids].mean(axis=0)
        return softmax(A @ self.W.T + self.b)

    def predict_proba(self, sentences):
        return self.predict_proba_tokens([tokenize(s) for s in sentences])

    def save(self, path):
        np.savez(path, W=self.W, b=self.b, labels=np.array(self.labels))

    @classmethod
    def load(cls, path, emb):
        with np.load(path) as f:
            return cls(f["W"], f["b"], [str(x) for x in f["labels"]], emb)
