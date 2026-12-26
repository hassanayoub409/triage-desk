"""Turns a model's intent probabilities into a routing decision a support desk can act on."""
from dataclasses import dataclass, field

import numpy as np

from .queues import URGENT, pretty, queue_of
from .text import tokenize


@dataclass
class Token:
    text: str
    known: bool
    influence: float = 0.0  # drop in the chosen intent's probability when this word is removed


@dataclass
class Decision:
    message: str
    intent: str
    queue: str
    confidence: float           # probability mass of the chosen queue
    intent_confidence: float
    alternatives: list          # [(intent, queue, prob)], best first
    queue_scores: dict          # queue -> probability
    tokens: list = field(default_factory=list)
    needs_human: bool = False

    @property
    def urgent(self):
        return self.queue in URGENT

    @property
    def intent_label(self):
        return pretty(self.intent)


def queue_probabilities(probs, labels):
    """Sum intent probabilities per queue. ``probs`` has shape (n, n_intents)."""
    queues = sorted({queue_of(l) for l in labels})
    col = {q: i for i, q in enumerate(queues)}
    M = np.zeros((len(labels), len(queues)))
    for j, l in enumerate(labels):
        M[j, col[queue_of(l)]] = 1.0
    return probs @ M, queues


def route(classifier, message, threshold=0.5, explain=True, top_k=3):
    toks = tokenize(message)
    known = [w for w in toks if w in classifier.emb]
    # Every engine skips words it does not know, so pass the message as written.
    probs = classifier.predict_proba_tokens([toks])[0]
    labels = classifier.labels

    qp, queues = queue_probabilities(probs[None], labels)
    qp = qp[0]
    # Route to the most likely queue, and inside it to its most likely intent.
    q_best = queues[int(np.argmax(qp))]
    in_queue = [j for j, l in enumerate(labels) if queue_of(l) == q_best]
    j_best = max(in_queue, key=lambda j: probs[j])

    order = np.argsort(-probs)[:top_k]
    decision = Decision(
        message=message,
        intent=labels[j_best],
        queue=q_best,
        confidence=float(qp.max()),
        intent_confidence=float(probs[j_best]),
        alternatives=[(labels[j], queue_of(labels[j]), float(probs[j])) for j in order],
        queue_scores={q: float(p) for q, p in zip(queues, qp)},
    )
    decision.needs_human = decision.confidence < threshold or not known

    tokens = [Token(w, w in classifier.emb) for w in toks]
    if explain and len(known) > 1:
        # Occlusion: remove each known word in turn and see how much the chosen intent loses.
        variants = []
        positions = [i for i, t in enumerate(tokens) if t.known]
        for i in positions:
            variants.append([t.text for k, t in enumerate(tokens) if k != i])
        p_without = classifier.predict_proba_tokens(variants)[:, j_best]
        for i, p in zip(positions, p_without):
            tokens[i].influence = float(probs[j_best] - p)
    decision.tokens = tokens
    return decision


def route_many(classifier, messages, threshold=0.5):
    """Fast batch routing without per-word explanations."""
    token_lists = [tokenize(m) for m in messages]
    probs = classifier.predict_proba_tokens(token_lists)
    qp, queues = queue_probabilities(probs, classifier.labels)
    out = []
    for m, toks, p, q in zip(messages, token_lists, probs, qp):
        toks = [w for w in toks if w in classifier.emb]
        qi = int(np.argmax(q))
        in_queue = [j for j, l in enumerate(classifier.labels) if queue_of(l) == queues[qi]]
        j = max(in_queue, key=lambda j: p[j])
        out.append(Decision(m, classifier.labels[j], queues[qi], float(q[qi]), float(p[j]),
                            [], {}, [], needs_human=q[qi] < threshold or not toks))
    return out
