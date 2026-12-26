from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

EMBEDDINGS = MODELS_DIR / "glove50_100k.npz"
SOFTMAX = MODELS_DIR / "softmax_v1.npz"
LSTM = MODELS_DIR / "lstm_v2.npz"
RESULTS = MODELS_DIR / "results.json"
SAMPLE_INBOX = DATA_DIR / "sample_inbox.csv"
TFIDF = MODELS_DIR / "tfidf_baseline.npz"
