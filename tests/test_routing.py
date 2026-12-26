import numpy as np

from triage import queues
from triage.data import read_split
from triage.ensemble import Ensemble, best_weight
from triage.router import queue_probabilities, route, route_many
from triage.tfidf import TfidfClassifier, export, fit


def test_every_banking77_intent_is_in_exactly_one_queue():
    intents = set(read_split("train")[1]) | set(read_split("test")[1])
    listed = [i for group in queues.QUEUES.values() for i in group]
    assert len(listed) == len(set(listed)) == 77
    assert set(listed) == intents


class FixedModel:
    """Returns preset probabilities; every word counts as known."""

    def __init__(self, labels, probs):
        self.labels, self.probs = labels, np.asarray(probs, float)
        self.emb = _AllKnown()

    def predict_proba_tokens(self, token_lists):
        return np.tile(self.probs, (len(token_lists), 1))


class _AllKnown:
    def __contains__(self, word):
        return True


def test_routes_by_queue_mass_not_single_intent():
    # One Transfers intent is the single most likely, but Cards holds more mass overall.
    labels = ["card_arrival", "card_linking", "pending_transfer"]
    m = FixedModel(labels, [0.3, 0.3, 0.4])
    d = route(m, "where is it", threshold=0.5)
    assert d.queue == "Cards" and d.intent in ("card_arrival", "card_linking")
    assert abs(d.confidence - 0.6) < 1e-9 and not d.needs_human
    assert route(m, "where is it", threshold=0.7).needs_human


def test_urgent_queue_is_flagged():
    m = FixedModel(["compromised_card", "card_arrival"], [0.9, 0.1])
    assert route(m, "someone used my card").urgent


def test_route_many_agrees_with_route():
    m = FixedModel(["card_arrival", "pending_transfer"], [0.2, 0.8])
    one = route(m, "hello there", threshold=0.5)
    many = route_many(m, ["hello there"], threshold=0.5)[0]
    assert (one.queue, one.intent, one.needs_human) == (many.queue, many.intent, many.needs_human)


def test_queue_probabilities_sum_to_one():
    labels = ["card_arrival", "pending_transfer", "exchange_rate", "card_linking"]
    p = np.random.default_rng(0).dirichlet(np.ones(4), size=5)
    qp, names = queue_probabilities(p, labels)
    assert np.allclose(qp.sum(1), 1) and len(names) == 3


def test_numpy_tfidf_matches_sklearn(tmp_path):
    texts = ["my card has not arrived", "card still not here", "cancel my transfer",
             "transfer is pending", "what is the exchange rate", "rate for euros"]
    y = np.array([0, 0, 1, 1, 2, 2])
    vec, clf = fit(texts, y, C=10)
    export(vec, clf, tmp_path / "t.npz", ["a", "b", "c"])
    ours = TfidfClassifier.load(tmp_path / "t.npz")
    queries = ["has my card arrived yet", "pending transfer", "unknown words entirely"]
    assert np.allclose(ours.predict_proba(queries), clf.predict_proba(vec.transform(queries)), atol=2e-3)


def test_ensemble_weights_and_best_weight():
    labels = ["card_arrival", "pending_transfer"]
    a, b = FixedModel(labels, [0.9, 0.1]), FixedModel(labels, [0.3, 0.7])
    assert np.allclose(Ensemble([a, b], [0.5, 0.5]).predict_proba(["x"]), [[0.6, 0.4]])
    pa = np.array([[0.9, 0.1], [0.6, 0.4]])
    pb = np.array([[0.4, 0.6], [0.1, 0.9]])
    assert best_weight(pa, pb, np.array([0, 1])) not in (0.0, 1.0)
