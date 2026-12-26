"""Download GloVe 6B 50d and save the compact vocabulary the app ships with.

    python scripts/prepare_embeddings.py

Keeps the 100,000 most frequent words plus every word that appears in Banking77,
stored as float16 (about 10 MB). Covers 99.5% of the words in Banking77.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage.data import read_split  # noqa: E402
from triage.embeddings import read_glove_text, save_compact  # noqa: E402
from triage.paths import EMBEDDINGS, RAW_DIR  # noqa: E402
from triage.text import tokenize  # noqa: E402

# GloVe 6B 50d (Wikipedia 2014 + Gigaword 5), as mirrored by the gensim-data project.
GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
             "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz")
LIMIT = 100_000


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gz = RAW_DIR / "glove-wiki-gigaword-50.gz"
    if not gz.exists():
        print("Downloading GloVe (66 MB)...")
        urllib.request.urlretrieve(GLOVE_URL, gz)
    corpus = set()
    for split in ("train", "test"):
        for text in read_split(split)[0]:
            corpus.update(tokenize(text))
    words, vectors = read_glove_text(gz, limit=LIMIT, keep=corpus)
    EMBEDDINGS.parent.mkdir(exist_ok=True)
    save_compact(EMBEDDINGS, words, vectors)
    print(f"Saved {len(words):,} words to {EMBEDDINGS} ({EMBEDDINGS.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
