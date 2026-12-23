"""A GRU cell with the same interface as :class:`~seq_gates.lstm.LSTM`.

PyTorch's parameterisation, which is the one most code uses::

    z_t = sigma(Wx_z x_t + Wh_z h_{t-1} + b_z)              update gate
    r_t = sigma(Wx_r x_t + Wh_r h_{t-1} + b_r)              reset gate
    n_t = tanh (Wx_n x_t + Wh_n (r_t * h_{t-1}) + b_n)      candidate
    h_t = (1 - z_t) * n_t + z_t * h_{t-1}

Differences from the LSTM that are not cosmetic:

* there is no cell state, so there is no additive path that bypasses the
  pointwise nonlinearity.  The hidden state is both memory and output, and the
  gradient must still pass through ``tanh``.
* the reset gate multiplies the *recurrent* projection, not the input one.
  That is why ``dWh_n`` uses ``a = h @ Wh_n`` and the gradient arrives through
  ``r * a`` instead of through ``n`` directly.
* there are 3 gate blocks instead of 4, so at equal hidden size a GRU has
  roughly 75% of an LSTM's recurrent parameters.  At equal parameter budget you
  can afford a wider GRU, which is why "GRU is cheaper" is only half a claim.

The ``(1 - z) * n + z * h`` writing (rather than ``z * h + (1 - z) * n``) is the
same arithmetic; it is spelled this way because the backward pass below reads
left to right with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nn import orthogonal, sigmoid


@dataclass
class GRUState:
    h: np.ndarray


class GRU:
    """Single-layer GRU with a linear readout from ``h``."""

    def __init__(self, vocab: int, hidden: int = 64, seed: int = 0, in_scale: float = 0.08) -> None:
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        h = self.hidden
        rng = np.random.default_rng(seed)
        self.Wx = rng.uniform(-in_scale, in_scale, size=(self.vocab, 3 * h))
        self.Wh = np.concatenate([orthogonal(rng, h) for _ in range(3)], axis=1)
        self.b = np.zeros(3 * h)
        self.Wy = rng.normal(0.0, 1.0 / np.sqrt(h), size=(h, self.vocab))
        self.by = np.zeros(self.vocab)

    def params(self) -> dict[str, np.ndarray]:
        return {"Wx": self.Wx, "Wh": self.Wh, "b": self.b, "Wy": self.Wy, "by": self.by}

    def config(self) -> dict:
        return {"arch": "gru", "vocab": self.vocab, "hidden": self.hidden}

    def forward(self, ids: np.ndarray, state: GRUState | None = None):
        b, t = ids.shape
        h = self.hidden
        h_t = np.zeros((b, h)) if state is None else state.h.copy()

        hs = np.empty((b, t, h))
        cache = {
            "ids": ids,
            "h_prev": np.empty((b, t, h)),
            "z": np.empty((b, t, h)),
            "r": np.empty((b, t, h)),
            "n": np.empty((b, t, h)),
            "a": np.empty((b, t, h)),  # a_t = h_{t-1} @ Wh_n
        }
        for step in range(t):
            xw = self.Wx[ids[:, step]]
            h_prev = h_t
            z_pre = xw[:, :h] + h_prev @ self.Wh[:, :h] + self.b[:h]
            r_pre = xw[:, h : 2 * h] + h_prev @ self.Wh[:, h : 2 * h] + self.b[h : 2 * h]
            z = sigmoid(z_pre)
            r = sigmoid(r_pre)
            a = h_prev @ self.Wh[:, 2 * h :]
            n = np.tanh(xw[:, 2 * h :] + r * a + self.b[2 * h :])
            h_t = (1.0 - z) * n + z * h_prev

            hs[:, step] = h_t
            cache["h_prev"][:, step] = h_prev
            cache["z"][:, step] = z
            cache["r"][:, step] = r
            cache["n"][:, step] = n
            cache["a"][:, step] = a

        cache["h_last"] = h_t
        return hs, cache

    def readout(self, hs: np.ndarray) -> np.ndarray:
        return hs @ self.Wy + self.by

    def backward(self, cache: dict, dhs: np.ndarray) -> dict[str, np.ndarray]:
        ids = cache["ids"]
        b, t = ids.shape
        h = self.hidden
        dWh = np.zeros_like(self.Wh)
        db = np.zeros_like(self.b)
        dzx = np.zeros((b, t, 3 * h))  # gradient into the (gathered) input projection
        dh_next = np.zeros((b, h))

        for step in range(t - 1, -1, -1):
            h_prev = cache["h_prev"][:, step]
            z = cache["z"][:, step]
            r = cache["r"][:, step]
            n = cache["n"][:, step]
            a = cache["a"][:, step]

            dh = dhs[:, step] + dh_next
            dn = dh * (1.0 - z)
            dz = dh * (h_prev - n)
            dh_next = dh * z

            dz_pre = dz * z * (1.0 - z)
            dnh = dn * (1.0 - n * n)

            da = dnh * r
            dr = dnh * a
            dr_pre = dr * r * (1.0 - r)

            dzx[:, step, :h] = dz_pre
            dzx[:, step, h : 2 * h] = dr_pre
            dzx[:, step, 2 * h :] = dnh

            dWh[:, :h] += h_prev.T @ dz_pre
            dWh[:, h : 2 * h] += h_prev.T @ dr_pre
            dWh[:, 2 * h :] += h_prev.T @ da

            db[:h] += dz_pre.sum(axis=0)
            db[h : 2 * h] += dr_pre.sum(axis=0)
            db[2 * h :] += dnh.sum(axis=0)

            dh_next += dz_pre @ self.Wh[:, :h].T
            dh_next += dr_pre @ self.Wh[:, h : 2 * h].T
            dh_next += da @ self.Wh[:, 2 * h :].T

        dWx = np.zeros_like(self.Wx)
        np.add.at(dWx, ids.reshape(-1), dzx.reshape(-1, 3 * h))
        return {"Wx": dWx, "Wh": dWh, "b": db}

    def loss_and_grad(self, x: np.ndarray, y: np.ndarray, mask: np.ndarray):
        from .nn import masked_cross_entropy

        hs, cache = self.forward(x)
        logits = self.readout(hs)
        loss, dlogits, probs = masked_cross_entropy(logits, y, mask)

        flat = dlogits.reshape(-1, self.vocab)
        dWy = hs.reshape(-1, self.hidden).T @ flat
        dby = flat.sum(axis=0)
        dhs = dlogits @ self.Wy.T

        grads = self.backward(cache, dhs)
        grads["Wy"] = dWy
        grads["by"] = dby
        pred = probs.argmax(axis=-1)
        valid = (mask > 0) & (y >= 0)
        acc = float((pred[valid] == y[valid]).mean()) if valid.any() else float("nan")
        return loss, grads, {"probs": probs, "acc": acc}

    def state_dict(self) -> dict[str, np.ndarray]:
        return {f"p_{k}": v for k, v in self.params().items()}

    def load_state_dict(self, arrays: dict[str, np.ndarray]) -> None:
        for k, p in self.params().items():
            p[...] = arrays[f"p_{k}"]

    def gate_means(self, cache: dict) -> dict[str, float]:
        return {
            "update": float(cache["z"].mean()),
            "reset": float(cache["r"].mean()),
            "candidate_abs": float(np.abs(cache["n"]).mean()),
            "hidden_abs": float(np.abs(cache["h_prev"]).mean()),
        }
