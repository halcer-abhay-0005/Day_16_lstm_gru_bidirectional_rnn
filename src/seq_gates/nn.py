"""Numerical bits shared by the LSTM and the GRU.

Kept deliberately small: stable sigmoid, softmax, masked cross-entropy,
orthogonal initialisation and Adam.  Nothing here knows what a gate is.
"""

from __future__ import annotations

import numpy as np

ClippedSigmoid = np.ndarray


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function (no overflow at |z| ~ 40)."""
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    """A random orthogonal matrix, used for recurrent weights.

    Identity-like recurrent weights keep the gradient norm near 1 at step 0,
    which is the whole reason a gated cell can be trained without the
    vanishing-gradient fight a tanh RNN puts up.
    """
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def masked_cross_entropy(
    logits: np.ndarray, y: np.ndarray, mask: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean token cross-entropy over valid positions.

    ``logits`` is (B, T, V), ``y`` is (B, T) with ``IGNORE`` where masked.
    Returns (loss, dlogits, probs).  ``dlogits`` is already divided by the
    number of valid tokens, so the caller can backprop it as-is.
    """
    b, t, v = logits.shape
    logits2 = logits.reshape(-1, v)
    probs = softmax(logits2)
    y_flat = y.reshape(-1)
    m_flat = mask.reshape(-1)
    valid = (m_flat > 0) & (y_flat >= 0)
    denom = max(float(valid.sum()), 1.0)
    safe_y = np.where(valid, y_flat, 0)
    picked = probs[np.arange(len(y_flat)), safe_y]
    loss = float(-np.sum(np.log(np.clip(picked[valid], 1e-12, 1.0))) / denom)
    dlogits = probs.copy()
    dlogits[np.arange(len(y_flat)), safe_y] -= 1.0
    dlogits[~valid] = 0.0
    dlogits /= denom
    return loss, dlogits.reshape(b, t, v), probs.reshape(b, t, v)


def accuracy(logits: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    pred = logits.argmax(axis=-1)
    valid = (mask > 0) & (y >= 0)
    if valid.sum() == 0:
        return float("nan")
    return float((pred[valid] == y[valid]).mean())


class Adam:
    """Adam with bias correction; state is keyed by parameter name."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for k, p in params.items():
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1**self.t)
            v_hat = self.v[k] / (1 - b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grads(grads: dict[str, np.ndarray], max_norm: float) -> tuple[float, bool]:
    """Scale all gradients by one global factor.  Returns (norm, clipped)."""
    if max_norm <= 0:
        total = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
        return total, False
    total = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
    if total > max_norm and total > 0:
        scale = max_norm / total
        for g in grads.values():
            g *= scale
        return total, True
    return total, False


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(p.size for p in params.values()))
