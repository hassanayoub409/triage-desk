"""Pre-trained GloVe word vectors (Pennington, Socher & Manning, 2014)."""
import gzip

import numpy as np


class Embeddings:
    """Holds the vocabulary in the same shape the assignment's helpers return.

    ``word_to_index`` starts at 1 so that index 0 can be the padding token,
    ``word_to_vec_map`` maps a word to its 50-d vector, and ``matrix[i]`` is the
    vector of the word with index ``i`` (row 0 is all zeros).
    """

    def __init__(self, words, vectors):
        self.words = list(words)
        self.matrix = np.vstack([np.zeros((1, vectors.shape[1]), np.float32),
                                 vectors.astype(np.float32)])
        self.word_to_index = {w: i + 1 for i, w in enumerate(self.words)}
        self.index_to_word = {i: w for w, i in self.word_to_index.items()}

    @property
    def dim(self):
        return self.matrix.shape[1]

    @property
    def word_to_vec_map(self):
        return _VecMap(self)

    def __contains__(self, word):
        return word in self.word_to_index

    def vector(self, word):
        return self.matrix[self.word_to_index[word]]

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["words"], f["vectors"])


class _VecMap:
    """Read-only dict view so the assignment-style code can use ``word_to_vec_map[w]``."""

    def __init__(self, emb):
        self._emb = emb

    def __contains__(self, word):
        return word in self._emb.word_to_index

    def __getitem__(self, word):
        return self._emb.vector(word)

    def __iter__(self):
        return iter(self._emb.words)

    def keys(self):
        return self._emb.words

    def __len__(self):
        return len(self._emb.words)


def read_glove_text(path, limit=None, keep=()):
    """Read a GloVe/word2vec text file (optionally .gz).

    GloVe files are ordered by corpus frequency, so ``limit`` keeps the most common
    words. Words in ``keep`` are retained even beyond the limit.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    keep = set(keep)
    words, vecs = [], []
    with opener(path, "rt", encoding="utf8") as f:
        first = f.readline().split()
        if len(first) != 2:  # plain GloVe has no "count dim" header line
            f.seek(0)
        for rank, line in enumerate(f):
            word, rest = line.rstrip("\n").split(" ", 1)
            if limit is None or rank < limit or word in keep:
                words.append(word)
                vecs.append(np.array(rest.split(), dtype=np.float32))
    return words, np.vstack(vecs)


def save_compact(path, words, vectors):
    """Save as float16 to keep the file small enough to ship in the repository."""
    np.savez_compressed(path, words=np.array(words), vectors=vectors.astype(np.float16))
