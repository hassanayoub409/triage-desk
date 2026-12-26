import numpy as np
import pytest

from triage.embeddings import Embeddings
from triage.lstm_v2 import LSTMClassifier, lstm_forward, sentences_to_indices
from triage.softmax_v1 import SoftmaxClassifier, model, sentence_to_avg, train_softmax
from triage.text import tokenize


def toy_embeddings():
    words = ["a", "b", "same", "near", "c", "d", "far", "left"]
    vecs = np.array([[3, 3], [2, 4], [3, 3], [3, 2], [-2, 1], [-1, 2], [-3, 0], [-3, 1]], np.float32)
    return Embeddings(words, vecs)


def test_tokenize_handles_punctuation_contractions_and_app_words():
    assert tokenize("My card hasn't arrived?!") == ["my", "card", "has", "not", "arrived"]
    assert tokenize("Can't TOPUP my account") == ["can", "not", "top", "up", "my", "account"]
    assert tokenize("top-up via Apple Pay") == ["top", "up", "via", "apple", "pay"]


def test_sentence_to_avg_skips_unknown_words_and_divides_by_count():
    wv = toy_embeddings().word_to_vec_map
    assert np.allclose(sentence_to_avg("a b far left", wv), [-0.25, 2.0])
    assert np.allclose(sentence_to_avg("zzz a b far left qqq", wv), [-0.25, 2.0])
    assert np.array_equal(sentence_to_avg("nothing known here", wv), [0, 0])


def test_assignment_model_separates_two_clusters():
    wv = toy_embeddings().word_to_vec_map
    X = np.array(["a b same", "a near", "same near b", "c d far", "d left", "far left c"])
    Y = np.array([0, 0, 0, 1, 1, 1])
    np.random.seed(10)
    pred, W, _ = model(X, Y, wv, 0.0025, 110)
    assert W.shape == (2, 2)
    assert np.array_equal(pred, Y)


def test_fast_trainer_learns_the_same_task():
    emb = toy_embeddings()
    clf_A = np.array([[3, 3], [2.5, 3.5], [-2, 1], [-2.5, 1]], np.float32)
    y = np.array([0, 0, 1, 1])
    W, b = train_softmax(clf_A, y, 2, epochs=200, lr=0.05, batch_size=4)
    clf = SoftmaxClassifier(W, b, ["pos", "neg"], emb)
    assert clf.predict_proba(["a same", "far left"]).argmax(1).tolist() == [0, 1]


def test_sentences_to_indices_matches_the_assignment_and_pre_pads():
    w2i = {w: i + 1 for i, w in enumerate(["i", "like", "learning", "deep", "machine", "love", "smile"])}
    X = ["I like deep learning", "deep love machine", "machine learning smile", "$"]
    assert sentences_to_indices(X, w2i, 4).tolist() == [[1, 2, 4, 3], [4, 6, 5, 0],
                                                       [5, 3, 7, 0], [0, 0, 0, 0]]
    assert sentences_to_indices(X, w2i, 4, pre_pad=True).tolist() == [[1, 2, 4, 3], [0, 4, 6, 5],
                                                                     [0, 5, 3, 7], [0, 0, 0, 0]]


def test_numpy_lstm_matches_keras(tmp_path):
    keras = pytest.importorskip("keras")
    from triage.lstm_v2 import Emojify_V2, export_weights

    emb = toy_embeddings()
    keras.utils.set_random_seed(0)
    net = Emojify_V2((6,), emb.matrix, 3, units=8)
    X = ["a b far", "left", "c d same near a b", "unknown words only"]
    idx = sentences_to_indices(X, emb.word_to_index, 6, pre_pad=True)
    expected = net.predict(idx, verbose=0)
    export_weights(net, tmp_path / "lstm.npz", ["x", "y", "z"], 6)
    got = LSTMClassifier.load(tmp_path / "lstm.npz", emb).predict_proba(X)
    assert np.allclose(expected, got, atol=1e-5)


def test_lstm_forward_shapes():
    rng = np.random.default_rng(0)
    hs = lstm_forward(rng.standard_normal((2, 5, 3)).astype(np.float32),
                      rng.standard_normal((3, 16)).astype(np.float32),
                      rng.standard_normal((4, 16)).astype(np.float32), np.zeros(16, np.float32))
    assert hs.shape == (2, 5, 4)
    assert np.all(np.abs(hs) < 1)


def test_teaching_adds_an_intent_without_touching_the_base_model(monkeypatch):
    from triage import queues, teach

    # Teaching registers the new intent in the global queue map; keep that local to this test.
    monkeypatch.setattr(queues, "QUEUES", {q: list(i) for q, i in queues.QUEUES.items()})
    monkeypatch.setattr(queues, "INTENT_TO_QUEUE", dict(queues.INTENT_TO_QUEUE))
    emb = toy_embeddings()
    rng = np.random.default_rng(0)
    u, n = 4, 2
    w = {"k1": rng.standard_normal((2, 4 * u)), "r1": rng.standard_normal((u, 4 * u)),
         "b1": np.zeros(4 * u), "k2": rng.standard_normal((u, 4 * u)),
         "r2": rng.standard_normal((u, 4 * u)), "b2": np.zeros(4 * u),
         "Wd": rng.standard_normal((u, n)), "bd": np.zeros(n)}
    w = {k: v.astype(np.float32) for k, v in w.items()}
    base = LSTMClassifier(w, ["card_arrival", "pending_transfer"], emb, max_len=5)
    monkeypatch.setattr(teach, "read_split", lambda _: (["a b", "same near", "c d", "far left"],
                                                        ["card_arrival", "card_arrival",
                                                         "pending_transfer", "pending_transfer"]))
    taught = teach.Teacher(base).teach({"savings_question": ("Savings", ["a far", "near left"])},
                                       epochs=5)
    assert taught.labels[-1] == "savings_question" and len(taught.labels) == 3
    p = taught.predict_proba(["a b far"])
    assert p.shape == (1, 3) and np.isclose(p.sum(), 1)
    assert base.w["Wd"].shape == (u, n)  # the original model is unchanged
