"""N-gram baselines, because a neural LM that cannot beat a trigram on 24k
characters has not earned the word "language model" yet.

The count model is an interpolated add-alpha n-gram::

    p(w | ctx) = sum_k weight_k * p_k(w | last k-1 tokens)

with ``p_k`` an add-alpha estimate.  No Kneser-Ney: the point is a floor, not a
leaderboard entry, and this version is short enough to read.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice

import numpy as np


@dataclass
class NGramLM:
    order: int
    vocab: int
    alpha: float = 0.1

    def __post_init__(self) -> None:
        self.counts: dict[int, Counter] = {k: Counter() for k in range(1, self.order + 1)}
        self.contexts: dict[int, Counter] = {k: Counter() for k in range(1, self.order + 1)}
        # Default interpolation weights lean on the longest matched context.
        if self.order == 1:
            base = np.ones(1)
        elif self.order == 2:
            base = np.array([0.7, 0.3])
        else:
            base = np.array([0.45, 0.25, 0.18, 0.12])[: self.order]
        self.weights = base / base.sum()

    def fit(self, ids: np.ndarray) -> "NGramLM":
        ids = np.asarray(ids)
        for k in range(1, self.order + 1):
            for i in range(k - 1, len(ids)):
                ctx = tuple(ids[i - k + 1 : i]) if k > 1 else ()
                self.counts[k][ctx + (int(ids[i]),)] += 1
                self.contexts[k][ctx] += 1
        return self

    def prob(self, history: np.ndarray, token: int) -> float:
        """Interpolate from the longest context that has any counts downward."""
        total = 0.0
        used = 0.0
        for k in range(min(self.order, len(history) + 1), 0, -1):
            ctx = tuple(int(v) for v in history[-(k - 1) :]) if k > 1 else ()
            num = self.counts[k].get(ctx + (token,), 0)
            den = self.contexts[k].get(ctx, 0)
            # A context seen zero times contributes no information; skip it
            # rather than smoothing noise into existence.
            if den == 0:
                continue
            w = self.weights[k - 1]
            p = (num + self.alpha) / (den + self.alpha * self.vocab)
            total += w * p
            used += w
        if used == 0:
            # Unigram counts always exist once fitted.
            return 1.0 / self.vocab
        return float(total / used)

    def evaluate(self, ids: np.ndarray) -> dict:
        ids = np.asarray(ids)
        nll = 0.0
        for i in range(1, len(ids)):
            nll -= np.log(self.prob(ids[:i], int(ids[i])))
        mean = nll / max(len(ids) - 1, 1)
        return {
            "loss": float(mean),
            "ppl": float(np.exp(mean)),
            "bpc": float(mean / np.log(2)),
            "tokens": int(len(ids) - 1),
        }


def unigram_baseline(train_ids: np.ndarray, test_ids: np.ndarray, vocab: int, alpha: float = 0.1) -> dict:
    return NGramLM(1, vocab, alpha=alpha).fit(train_ids).evaluate(test_ids)


def all_baselines(train_ids: np.ndarray, test_ids: np.ndarray, vocab: int, orders=(1, 2, 3, 4)) -> list[dict]:
    rows = []
    for order in orders:
        out = NGramLM(order, vocab).fit(train_ids).evaluate(test_ids)
        out["model"] = f"{order}-gram"
        out["order"] = order
        rows.append(out)
    return rows


def sample_ngram(model: NGramLM, seed_ids, n_tokens: int, rng: np.random.Generator) -> str:
    out = list(int(v) for v in seed_ids)
    for _ in range(n_tokens):
        history = np.array(out, dtype=np.int32)
        probs = np.array([model.prob(history, t) for t in range(model.vocab)])
        probs = np.clip(probs, 1e-12, None)
        probs /= probs.sum()
        out.append(int(rng.choice(model.vocab, p=probs)))
    return out
