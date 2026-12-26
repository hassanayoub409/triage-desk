"""Loads the trained routers (and builds the combined one) plus the measured results."""
import json

from triage import paths
from triage.embeddings import Embeddings
from triage.ensemble import Ensemble
from triage.lstm_v2 import LSTMClassifier
from triage.softmax_v1 import SoftmaxClassifier
from triage.tfidf import TfidfClassifier

# key -> (label shown in the app, class, file)
SPECS = {
    "v2": ("LSTM: reads word order", LSTMClassifier, paths.LSTM),
    "v1": ("Word-meaning average", SoftmaxClassifier, paths.SOFTMAX),
    "tfidf": ("TF-IDF baseline", TfidfClassifier, paths.TFIDF),
}
ENSEMBLE = "ensemble"
TAUGHT = "taught"


class Engines:
    def __init__(self):
        missing = [p.name for p in [paths.EMBEDDINGS, paths.RESULTS] + [s[2] for s in SPECS.values()]
                   if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing model files in models/: " + ", ".join(missing) +
                ".\nRun `python scripts/prepare_embeddings.py` and `python train.py`, "
                "or use notebooks/train_on_colab.ipynb.")
        self.emb = Embeddings.load(paths.EMBEDDINGS)
        self.results = json.loads(paths.RESULTS.read_text())
        loaded = {k: cls.load(path, self.emb) for k, (_, cls, path) in SPECS.items()}
        self.models, self.labels = {}, {}
        if ENSEMBLE in self.results["models"]:
            w = self.results["models"][ENSEMBLE]["lstm_weight"]
            self.models[ENSEMBLE] = Ensemble([loaded["v2"], loaded["tfidf"]], [w, 1 - w])
            self.labels[ENSEMBLE] = "LSTM + TF-IDF combined"
        for k, (label, _, _) in SPECS.items():
            self.models[k], self.labels[k] = loaded[k], label

    def add_taught(self, classifier):
        self.models[TAUGHT] = classifier
        self.labels[TAUGHT] = "LSTM + taught intents"

    def keys(self):
        return list(self.models)

    def default_key(self):
        """The engine with the best team accuracy on the validation split."""
        m = self.results["models"]
        return max(m, key=lambda k: m[k]["validation"]["queue_accuracy"])

    def threshold(self, key):
        """Confidence below which a message goes to a person (calibrated on validation)."""
        return self.results["models"]["v2" if key == TAUGHT else key]["threshold"]
