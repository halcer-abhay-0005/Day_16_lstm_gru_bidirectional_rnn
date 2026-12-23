"""An LSTM cell, unrolled over a whole window, with hand-derived BPTT.

The forward equations, in the order the code applies them::

    i_t = sigma(Wx_i x_t + Wh_i h_{t-1} + b_i)      input gate
    f_t = sigma(Wx_f x_t + Wh_f h_{t-1} + b_f)      forget gate
    o_t = sigma(Wx_o x_t + Wh_o h_{t-1} + b_o)      output gate
    g_t = tanh (Wx_g x_t + Wh_g h_{t-1} + b_g)      candidate
    c_t = f_t * c_{t-1} + i_t * g_t                 cell state
    h_t = o_t * tanh(c_t)                           hidden state

The cell state is the part that matters: it is touched only by a
multiplication with ``f_t`` and an addition, so ``dc_t/dc_{t-1} = f_t``.  When
``f`` sits near 1 the gradient walks back many steps without being squashed by
a tanh derivative at every step.  That single path is the difference between
this model and Day 15's vanilla RNN.

Three implementation choices worth knowing:

* ``x_t`` is a token id and ``Wx`` is a lookup table.  ``Wx[x_t]`` equals the
  one-hot matmul, minus the wasted zeros.  Gradients are scattered back with
  ``np.add.at``.
* The forget-gate bias starts at 1.0, so a fresh cell defaults to remembering.
  With a zero bias the forget gate starts at 0.5 and long-range credit has to
  climb out of a hole before it can learn anything.
* Recurrent weights are block-orthogonal per gate.  A random Gaussian init at
  hidden 64 gives a spectral radius above 1 and unstable first epochs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nn import orthogonal, sigmoid


@dataclass
class LSTMState:
    h: np.ndarray
    c: np.ndarray


class LSTM:
    """Single-layer LSTM with a linear readout from ``h``."""

    def __init__(
        self,
        vocab: int,
        hidden: int = 64,
        seed: int = 0,
        forget_bias: float = 1.0,
        in_scale: float = 0.08,
    ) -> None:
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        h = self.hidden
        rng = np.random.default_rng(seed)
        self.Wx = rng.uniform(-in_scale, in_scale, size=(self.vocab, 4 * h))
        self.Wh = np.concatenate([orthogonal(rng, h) for _ in range(4)], axis=1)
        self.b = np.zeros(4 * h)
        self.b[h : 2 * h] = forget_bias
        self.Wy = rng.normal(0.0, 1.0 / np.sqrt(h), size=(h, self.vocab))
        self.by = np.zeros(self.vocab)

    # -- parameter plumbing -------------------------------------------------
    def params(self) -> dict[str, np.ndarray]:
        return {"Wx": self.Wx, "Wh": self.Wh, "b": self.b, "Wy": self.Wy, "by": self.by}

    def config(self) -> dict:
        return {"arch": "lstm", "vocab": self.vocab, "hidden": self.hidden}

    # -- forward ------------------------------------------------------------
    def forward(self, ids: np.ndarray, state: LSTMState | None = None, clamp: dict[str, float] | None = None):
        """Run the cell over ``ids`` (B, T).  Returns hidden states (B, T, H).

        ``clamp`` overwrites a gate with a constant *after* it is computed.  It
        exists for the ablation table (set the forget gate to 0 and watch the
        loss), not for training: the cache then no longer matches the maths, so
        gradients from a clamped pass are meaningless.
        """
        b, t = ids.shape
        h = self.hidden
        h_t = np.zeros((b, h)) if state is None else state.h.copy()
        c_t = np.zeros((b, h)) if state is None else state.c.copy()

        hs = np.empty((b, t, h))
        cache = {
            "ids": ids,
            "h_prev": np.empty((b, t, h)),
            "c_prev": np.empty((b, t, h)),
            "i": np.empty((b, t, h)),
            "f": np.empty((b, t, h)),
            "o": np.empty((b, t, h)),
            "g": np.empty((b, t, h)),
            "tanh_c": np.empty((b, t, h)),
        }
        for step in range(t):
            xw = self.Wx[ids[:, step]]  # (B, 4H) -- the one-hot matmul, gathered
            h_prev = h_t
            z = xw + h_prev @ self.Wh + self.b
            i = sigmoid(z[:, :h])
            f = sigmoid(z[:, h : 2 * h])
            o = sigmoid(z[:, 2 * h : 3 * h])
            g = np.tanh(z[:, 3 * h :])
            if clamp:
                for gate_name, value in clamp.items():
                    if gate_name == "i":
                        i = np.full_like(i, value)
                    elif gate_name == "f":
                        f = np.full_like(f, value)
                    elif gate_name == "o":
                        o = np.full_like(o, value)
                    elif gate_name == "g":
                        g = np.full_like(g, value)
                    else:
                        raise ValueError(f"unknown gate {gate_name!r}")
            c_prev = c_t
            c_t = f * c_prev + i * g
            tanh_c = np.tanh(c_t)
            h_t = o * tanh_c

            hs[:, step] = h_t
            cache["h_prev"][:, step] = h_prev
            cache["c_prev"][:, step] = c_prev
            cache["i"][:, step] = i
            cache["f"][:, step] = f
            cache["o"][:, step] = o
            cache["g"][:, step] = g
            cache["tanh_c"][:, step] = tanh_c

        cache["h_last"], cache["c_last"] = h_t, c_t
        return hs, cache

    def readout(self, hs: np.ndarray) -> np.ndarray:
        """(B, T, H) -> (B, T, V) logits."""
        return hs @ self.Wy + self.by

    # -- backward -----------------------------------------------------------
    def backward(self, cache: dict, dhs: np.ndarray) -> dict[str, np.ndarray]:
        """Backprop through time.

        ``dhs`` is dL/dh_t for every step, already scaled by the loss.  The
        initial state is a constant, so its gradient is dropped deliberately.
        """
        ids = cache["ids"]
        b, t = ids.shape
        h = self.hidden

        dz_all = np.zeros((b, t, 4 * h))
        dWh = np.zeros_like(self.Wh)
        db = np.zeros_like(self.b)
        dh_next = np.zeros((b, h))
        dc_next = np.zeros((b, h))

        for step in range(t - 1, -1, -1):
            i = cache["i"][:, step]
            f = cache["f"][:, step]
            o = cache["o"][:, step]
            g = cache["g"][:, step]
            tanh_c = cache["tanh_c"][:, step]
            c_prev = cache["c_prev"][:, step]
            h_prev = cache["h_prev"][:, step]

            dh = dhs[:, step] + dh_next
            do = dh * tanh_c
            dc = dc_next + dh * o * (1.0 - tanh_c * tanh_c)

            dz_i = dc * g * i * (1.0 - i)
            dz_f = dc * c_prev * f * (1.0 - f)
            dz_o = do * o * (1.0 - o)
            dz_g = dc * i * (1.0 - g * g)
            dz = np.concatenate([dz_i, dz_f, dz_o, dz_g], axis=1)

            dWh += h_prev.T @ dz
            db += dz.sum(axis=0)
            dz_all[:, step] = dz

            dh_next = dz @ self.Wh.T
            dc_next = dc * f

        dWx = np.zeros_like(self.Wx)
        np.add.at(dWx, ids.reshape(-1), dz_all.reshape(-1, 4 * h))
        return {"Wx": dWx, "Wh": dWh, "b": db}

    # -- one-shot loss + gradient ------------------------------------------
    def loss_and_grad(self, x: np.ndarray, y: np.ndarray, mask: np.ndarray):
        from .nn import masked_cross_entropy

        hs, cache = self.forward(x)
        logits = self.readout(hs)
        loss, dlogits, probs = masked_cross_entropy(logits, y, mask)

        flat = dlogits.reshape(-1, self.vocab)
        hs_flat = hs.reshape(-1, self.hidden)
        dWy = hs_flat.T @ flat
        dby = flat.sum(axis=0)
        dhs = dlogits @ self.Wy.T

        grads = self.backward(cache, dhs)
        grads["Wy"] = dWy
        grads["by"] = dby
        pred = probs.argmax(axis=-1)
        valid = (mask > 0) & (y >= 0)
        acc = float((pred[valid] == y[valid]).mean()) if valid.any() else float("nan")
        return loss, grads, {"probs": probs, "acc": acc}

    # -- persistence --------------------------------------------------------
    def state_dict(self) -> dict[str, np.ndarray]:
        return {f"p_{k}": v for k, v in self.params().items()}

    def load_state_dict(self, arrays: dict[str, np.ndarray]) -> None:
        for k, p in self.params().items():
            p[...] = arrays[f"p_{k}"]

    def gate_means(self, cache: dict) -> dict[str, float]:
        """Average gate activation over a forward pass -- the cheap diagnostic."""
        return {
            "input": float(cache["i"].mean()),
            "forget": float(cache["f"].mean()),
            "output": float(cache["o"].mean()),
            "candidate_abs": float(np.abs(cache["g"]).mean()),
            "cell_abs": float(np.abs(cache["c_prev"]).mean()),
            "hidden_abs": float(np.abs(cache["tanh_c"]).mean()),
        }
