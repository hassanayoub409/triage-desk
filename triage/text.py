"""Tokenisation that matches the vocabulary of GloVe 6B.

The assignment used ``sentence.lower().split()``, which keeps punctuation glued to
words ("card?" is not in GloVe). Real customer messages are full of punctuation,
contractions and app jargon, so we split on non-alphanumerics and expand the
handful of forms GloVe does not know.
"""
import re

# Contractions are expanded before punctuation is stripped.
_CONTRACTIONS = [
    (r"won't", "will not"), (r"can't", "can not"), (r"n't\b", " not"),
    (r"'m\b", " am"), (r"'re\b", " are"), (r"'ve\b", " have"),
    (r"'ll\b", " will"), (r"'d\b", " would"),
]

# Spellings common in support messages that GloVe 6B (2014 news + Wikipedia) lacks.
NORMALISE = {
    "topup": "top up", "topups": "top ups", "toped": "topped", "topped-up": "topped up",
    "cant": "can not", "dont": "do not", "didnt": "did not", "doesnt": "does not",
    "isnt": "is not", "wasnt": "was not", "wont": "will not", "havent": "have not",
    "hasnt": "has not", "shouldnt": "should not", "couldnt": "could not",
    "im": "i am", "ive": "i have",
    "cryptocurrency": "crypto currency", "cryptocurrencies": "crypto currencies",
}

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(sentence):
    """Lower-case a sentence and return its list of word tokens."""
    s = sentence.lower().replace("’", "'")
    for pattern, repl in _CONTRACTIONS:
        s = re.sub(pattern, repl, s)
    words = []
    for w in _WORD.findall(s):
        words.extend(NORMALISE[w].split() if w in NORMALISE else [w])
    return words
