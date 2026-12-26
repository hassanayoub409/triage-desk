"""Train and evaluate every model, then write what the app needs into models/.

    python train.py                 # full run, about 30 minutes on a laptop CPU
    python train.py --quick         # 2-minute smoke run (few epochs, no learning curve)
    python train.py --reuse         # re-evaluate the saved models without retraining

Writes models/softmax_v1.npz, models/lstm_v2.npz, models/results.json and
data/sample_inbox.csv. GloVe must be prepared first (scripts/prepare_embeddings.py).

Protocol: Banking77's training set is split 90/10 (stratified) into *fit* and
*validation*. Hyperparameters, early stopping and the "needs a human" threshold
are chosen on validation; the official test set is only used for the reported
numbers.
"""
import argparse
import csv
import json
import math
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from triage import paths, tfidf
from triage.data import per_class_subset, read_split, stratified_split
from triage.embeddings import Embeddings
from triage.lstm_v2 import Emojify_V2, LSTMClassifier, export_weights, sentences_to_indices
from triage.queues import QUEUES, queue_of
from triage.router import queue_probabilities
from triage.ensemble import Ensemble, best_weight
from triage.softmax_v1 import SoftmaxClassifier, sentences_to_avgs, softmax, train_softmax
from triage.tfidf import TfidfClassifier

MAX_LEN = 50          # 99.9% of messages have fewer known words
TARGET_ACCURACY = 0.97  # the threshold is set so auto-routed messages reach this on validation


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- models -----------------------------------------------------------------
def tfidf_proba(model, texts):
    vec, clf = model
    return clf.predict_proba(vec.transform(texts))


def fit_v1(A, y, n_classes, epochs, seed=0):
    batch = 256 if len(y) > 2000 else 64
    return train_softmax(A, y, n_classes, epochs=epochs, l2=0.0, batch_size=batch, seed=seed)


def fit_v2(I_fit, y_fit, I_val, y_val, emb, n_classes, epochs, seed=0, verbose=2):
    import keras

    keras.utils.set_random_seed(seed)
    model = Emojify_V2((MAX_LEN,), emb.matrix, n_classes)
    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer=keras.optimizers.Adam(2e-3), metrics=["accuracy"])
    stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6,
                                         restore_best_weights=True)
    hist = model.fit(I_fit, y_fit, validation_data=(I_val, y_val), epochs=epochs,
                     batch_size=64, shuffle=True, callbacks=[stop], verbose=verbose)
    return model, hist.history


# ---- evaluation -------------------------------------------------------------
def summarise(probs, y, labels):
    """Accuracy at intent and queue level, plus the queue confusion matrix."""
    y_q = np.array([queue_of(labels[i]) for i in y])
    qp, queues = queue_probabilities(probs, labels)
    pred_q = np.array(queues)[qp.argmax(1)]
    conf = qp.max(1)
    per_queue = {q: float((pred_q[y_q == q] == q).mean()) for q in QUEUES}
    confusion = [[int(((y_q == a) & (pred_q == b)).sum()) for b in QUEUES] for a in QUEUES]
    return {
        "intent_accuracy": float((probs.argmax(1) == y).mean()),
        "queue_accuracy": float((pred_q == y_q).mean()),
        "per_queue_accuracy": per_queue,
        "queue_confusion": confusion,
    }, conf, pred_q == y_q


def threshold_curve(conf, correct):
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.02), 2):
        auto = conf >= t
        rows.append({"threshold": float(t), "coverage": float(auto.mean()),
                     "accuracy": float(correct[auto].mean()) if auto.any() else 1.0})
    return rows


def pick_threshold(curve):
    for row in curve:  # lowest threshold that already meets the target
        if row["accuracy"] >= TARGET_ACCURACY:
            return row["threshold"]
    return curve[-1]["threshold"]


def at_threshold(conf, correct, t):
    auto = conf >= t
    return {"threshold": t, "coverage": float(auto.mean()),
            "auto_accuracy": float(correct[auto].mean()) if auto.any() else None}


def mcnemar(right_a, right_b):
    """Exact two-sided McNemar test on paired per-message correctness."""
    a_only, b_only = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    n, k = a_only + b_only, min(a_only, b_only)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_first_right": a_only, "only_second_right": b_only, "p_value": p}


# ---- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few epochs, no learning curve")
    ap.add_argument("--reuse", action="store_true",
                    help="load the saved models and re-evaluate (keeps the saved learning curve)")
    args = ap.parse_args()
    previous = json.loads(paths.RESULTS.read_text()) if args.reuse else {}
    v1_epochs = [30] if args.quick else [100, 300, 600]
    v2_epochs = 2 if args.quick else 60

    emb = Embeddings.load(paths.EMBEDDINGS)
    X_all, y_all_names = read_split("train")
    X_test, y_test_names = read_split("test")
    labels = sorted(set(y_all_names))
    lid = {l: i for i, l in enumerate(labels)}
    y_all = np.array([lid[l] for l in y_all_names])
    y_test = np.array([lid[l] for l in y_test_names])
    fit_idx, val_idx = stratified_split(y_all, 0.1, seed=0)
    X_fit, y_fit = [X_all[i] for i in fit_idx], y_all[fit_idx]
    X_val, y_val = [X_all[i] for i in val_idx], y_all[val_idx]
    n = len(labels)
    log(f"fit {len(X_fit)}, validation {len(X_val)}, test {len(X_test)}, {n} intents")

    results = {"labels": labels, "max_len": MAX_LEN, "target_accuracy": TARGET_ACCURACY,
               "sizes": {"fit": len(X_fit), "validation": len(X_val), "test": len(X_test)},
               "models": {}}
    test_probs = {}

    def record(key, name, p_val, p_test, extra):
        s_val, c_val, ok_val = summarise(p_val, y_val, labels)
        s_test, c_test, ok_test = summarise(p_test, y_test, labels)
        curve = threshold_curve(c_val, ok_val)
        t = pick_threshold(curve)
        results["models"][key] = {
            "name": name, **extra,
            "validation": {k: s_val[k] for k in ("intent_accuracy", "queue_accuracy")},
            "test": s_test,
            "threshold": t,
            "test_at_threshold": at_threshold(c_test, ok_test, t),
            "threshold_curve_test": threshold_curve(c_test, ok_test),
        }
        test_probs[key] = p_test
        log(f"{name}: test intent {s_test['intent_accuracy']:.3f}, queue {s_test['queue_accuracy']:.3f}, "
            f"threshold {t} -> auto-routes {results['models'][key]['test_at_threshold']['coverage']:.0%}")

    def kept(key, *fields):
        old = previous.get("models", {}).get(key, {})
        return {f: old[f] for f in fields if f in old}

    # Baseline: TF-IDF uni+bigrams + logistic regression, C tuned on validation.
    if args.reuse:
        extra = kept("tfidf", "hyperparameters")
    else:
        candidates = []
        for C in ([10] if args.quick else [3, 10, 30, 100]):
            model = tfidf.fit(X_fit, y_fit, C)
            acc = (tfidf_proba(model, X_val).argmax(1) == y_val).mean()
            log(f"TF-IDF C={C}: validation {acc:.3f}")
            candidates.append((acc, C, model))
        _, C, (vec, clf) = max(candidates, key=lambda c: c[0])
        tfidf.export(vec, clf, paths.TFIDF, labels)
        extra = {"hyperparameters": {"C": C}}
    # Evaluate the exported NumPy scorer: it is what the app runs.
    base = TfidfClassifier.load(paths.TFIDF)
    record("tfidf", "TF-IDF + logistic regression (baseline)",
           base.predict_proba(X_val), base.predict_proba(X_test), extra)

    # Emojifier-V1: averaged GloVe + softmax.
    A_fit, A_test = sentences_to_avgs(X_fit, emb), sentences_to_avgs(X_test, emb)
    if args.reuse:
        v1 = SoftmaxClassifier.load(paths.SOFTMAX, emb)
        extra = kept("v1", "hyperparameters")
    else:
        A_val = sentences_to_avgs(X_val, emb)
        candidates = []
        for ep in v1_epochs:
            W, b = fit_v1(A_fit, y_fit, n, ep)
            acc = (softmax(A_val @ W.T + b).argmax(1) == y_val).mean()
            log(f"V1 epochs={ep}: validation {acc:.3f}")
            candidates.append((acc, ep, W, b))
        _, ep, W, b = max(candidates, key=lambda c: c[0])
        v1 = SoftmaxClassifier(W, b, labels, emb)
        v1.save(paths.SOFTMAX)
        extra = {"hyperparameters": {"epochs": ep}}
    record("v1", "Word-meaning average (Emojifier-V1)",
           v1.predict_proba(X_val), v1.predict_proba(X_test), extra)

    # Emojifier-V2: GloVe -> LSTM -> LSTM -> softmax.
    to_idx = lambda X: sentences_to_indices(X, emb.word_to_index, MAX_LEN, pre_pad=True)  # noqa: E731
    I_fit, I_val, I_test = to_idx(X_fit), to_idx(X_val), to_idx(X_test)
    if args.reuse:
        extra = kept("v2", "history", "best_epoch", "train_minutes", "numpy_parity")
    else:
        t0 = time.time()
        model, history = fit_v2(I_fit, y_fit, I_val, y_val, emb, n, v2_epochs)
        export_weights(model, paths.LSTM, labels, MAX_LEN)
        # The app runs the NumPy re-implementation, so check it matches Keras.
        p_keras = model.predict(I_test[:200], verbose=0)
        parity = float(np.abs(p_keras - LSTMClassifier.load(paths.LSTM, emb)
                              .predict_proba(X_test[:200])).max())
        log(f"NumPy vs Keras max difference: {parity:.2e}")
        extra = {"history": {k: [float(x) for x in v] for k, v in history.items()},
                 "best_epoch": int(np.argmax(history["val_accuracy"]) + 1),
                 "train_minutes": round((time.time() - t0) / 60, 1), "numpy_parity": parity}
    v2 = LSTMClassifier.load(paths.LSTM, emb)
    p2_val = v2.predict_proba(X_val)
    record("v2", "Word-order aware LSTM (Emojifier-V2)", p2_val, v2.predict_proba(X_test), extra)

    # LSTM + TF-IDF: average the probabilities, weight chosen on validation.
    pb_val = base.predict_proba(X_val)
    w = best_weight(p2_val, pb_val, y_val)
    log(f"Ensemble weight on the LSTM (validation): {w:.2f}")
    combo = Ensemble([v2, base], [w, 1 - w])
    record("ensemble", "LSTM + TF-IDF (probability average)",
           w * p2_val + (1 - w) * pb_val, combo.predict_proba(X_test), {"lstm_weight": w})
    results["ensemble_vs_baseline"] = mcnemar(test_probs["ensemble"].argmax(1) == y_test,
                                              test_probs["tfidf"].argmax(1) == y_test)
    log(f"Ensemble vs TF-IDF on test: {results['ensemble_vs_baseline']}")

    # Messages where reading word order changed the answer (V1 wrong, V2 right).
    p1, p2 = test_probs["v1"].argmax(1), test_probs["v2"].argmax(1)
    rng = np.random.default_rng(0)
    def examples(mask, k=8):
        idx = rng.permutation(np.flatnonzero(mask))[:k]
        return [{"text": X_test[i], "true": labels[y_test[i]], "v1": labels[p1[i]],
                 "v2": labels[p2[i]]} for i in idx]
    results["examples"] = {
        "order_helps": examples((p1 != y_test) & (p2 == y_test)),
        "both_wrong": examples((p1 != y_test) & (p2 != y_test)),
        "counts": {"v1_wrong_v2_right": int(((p1 != y_test) & (p2 == y_test)).sum()),
                   "v1_right_v2_wrong": int(((p1 == y_test) & (p2 != y_test)).sum())},
    }

    # Learning curve: how many labelled examples per intent does each model need?
    if args.reuse and "learning_curve" in previous:
        results["learning_curve"] = previous["learning_curve"]
    elif not args.quick:
        curve = {"per_class": [], "tfidf": [], "v1": [], "v2": []}
        for k in (5, 10, 20, 50):
            curve["per_class"].append(k)
            a_t, a_1, a_2 = [], [], []
            for seed in range(3):
                idx = per_class_subset(y_fit, k, seed)
                Xs = [X_fit[i] for i in idx]
                a_t.append((tfidf_proba(tfidf.fit(Xs, y_fit[idx], 30), X_test).argmax(1) == y_test).mean())
                W, b = fit_v1(A_fit[idx], y_fit[idx], n, 600, seed)
                a_1.append((softmax(A_test @ W.T + b).argmax(1) == y_test).mean())
                if seed == 0:  # the LSTM is slower to train: one run per size
                    m_k, _ = fit_v2(I_fit[idx], y_fit[idx], I_val, y_val, emb, n, 100, seed, verbose=0)
                    a_2.append((m_k.predict(I_test, verbose=0).argmax(1) == y_test).mean())
            for key, vals in (("tfidf", a_t), ("v1", a_1), ("v2", a_2)):
                curve[key].append(float(np.mean(vals)))
            log(f"{k}/intent: TF-IDF {np.mean(a_t):.3f}  V1 {np.mean(a_1):.3f}  V2 {np.mean(a_2):.3f}")
        k_all = int(np.bincount(y_fit).mean())
        curve["per_class"].append(k_all)
        for key in ("tfidf", "v1", "v2"):
            curve[key].append(results["models"][key]["test"]["intent_accuracy"])
        results["learning_curve"] = curve

    paths.RESULTS.write_text(json.dumps(results, indent=1))
    log(f"Wrote {paths.RESULTS}")

    # A small demo inbox drawn from the test set (with the correct intents, for scoring).
    pick = np.random.default_rng(7).permutation(len(X_test))[:60]
    with open(paths.SAMPLE_INBOX, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["message", "true_intent"])
        for i in pick:
            w.writerow([X_test[i], y_test_names[i]])
    log(f"Wrote {paths.SAMPLE_INBOX}")


if __name__ == "__main__":
    main()
