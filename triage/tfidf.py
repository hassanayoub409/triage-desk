"""The baseline to beat: TF-IDF over words and word pairs + logistic regression.

Trained with scikit-learn, exported to plain arrays, and scored here in NumPy
with the same formulas (sublinear tf, smoothed idf, L2 normalisation, softmax).
"""
import numpy as np

from .softmax_v1 import softmax
from .text import tokenize


def fit(texts, y, C=30.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                          ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(C=C, max_iter=3000).fit(vec.fit_transform(texts), y)
    return vec, clf


def export(vec, clf, path, labels):
    terms = np.array([str(t) for t in vec.get_feature_names_out()])
    np.savez_compressed(path, terms=terms, idf=vec.idf_.astype(np.float32),
                        coef=clf.coef_.astype(np.float16), intercept=clf.intercept_,
                        labels=np.array(labels))


def _ngrams(tokens):
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


class TfidfClassifier:
    name = "TF-IDF baseline"

    def __init__(self, terms, idf, coef, intercept, labels):
        self.index = {t: i for i, t in enumerate(terms)}
        self.idf, self.coef, self.intercept = idf, coef.astype(np.float32), intercept
        self.labels = list(labels)
        self.emb = _TermVocab(self.index)

    def _features(self, tokens):
        counts = {}
        for g in _ngrams(tokens):
            j = self.index.get(g)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        x = np.zeros(len(self.idf), np.float32)
        for j, c in counts.items():
            x[j] = (1.0 + np.log(c)) * self.idf[j]
        norm = np.linalg.norm(x)
        return x / norm if norm > 0 else x

    def predict_proba_tokens(self, token_lists):
        X = np.stack([self._features(t) for t in token_lists])
        return softmax(X @ self.coef.T + self.intercept)

    def predict_proba(self, sentences):
        return self.predict_proba_tokens([tokenize(s) for s in sentences])

    @classmethod
    def load(cls, path, emb=None):  # emb unused; same signature as the other engines
        with np.load(path) as f:
            return cls([str(t) for t in f["terms"]], f["idf"], f["coef"], f["intercept"],
                       [str(x) for x in f["labels"]])


class _TermVocab:
    """Lets the router ask ``word in classifier.emb``: a word counts as known if the
    baseline has seen it in training (it has no notion of similar words)."""

    def __init__(self, index):
        self._index = index

    def __contains__(self, word):
        return word in self._index
