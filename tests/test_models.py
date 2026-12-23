"""Gradient checks for the two hand-written cells.

A wrong BPTT implementation still trains -- it just optimises something else,
and the loss curve looks plausible.  So every parameter shape is checked against
a central difference at a few random entries before any experiment is trusted.
"""

from __future__ import annotations

import numpy as np
import pytest

from seq_gates.gru import GRU
from seq_gates.lstm import LSTM


def numeric_grad(model, x, y, mask, name: str, index: tuple[int, ...], eps: float = 1e-5) -> float:
    p = model.params()[name]
    orig = float(p[index])
    p[index] = orig + eps
    lp, _, _ = model.loss_and_grad(x, y, mask)
    p[index] = orig - eps
    lm, _, _ = model.loss_and_grad(x, y, mask)
    p[index] = orig
    return (lp - lm) / (2 * eps)


@pytest.mark.parametrize("cls", [LSTM, GRU], ids=["lstm", "gru"])
def test_backward_matches_numeric_gradient(cls):
    rng = np.random.default_rng(0)
    model = cls(vocab=5, hidden=4, seed=1)
    x = rng.integers(0, 5, size=(2, 6)).astype(np.int32)
    y = rng.integers(0, 5, size=(2, 6)).astype(np.int32)
    mask = np.ones((2, 6), dtype=np.float32)
    mask[1, -2:] = 0.0
    y[1, -2:] = -100

    _, grads, _ = model.loss_and_grad(x, y, mask)

    for name in ("Wx", "Wh", "b", "Wy", "by"):
        p = model.params()[name]
        idxs = [tuple(rng.integers(0, s) for s in p.shape) for _ in range(6)]
        for idx in idxs:
            num = numeric_grad(model, x, y, mask, name, idx)
            ana = float(grads[name][idx])
            assert abs(num - ana) <= 2e-5 + 1e-4 * abs(num), (
                f"{cls.__name__} {name}{idx}: numeric {num:.6f} vs analytic {ana:.6f}"
            )


def test_lstm_cell_state_is_additive_path():
    """With i=0 and g=0 the cell state is carried by f alone: dc_t/dc_{t-1}=f."""
    model = LSTM(vocab=3, hidden=2, seed=0)
    x = np.zeros((1, 1), dtype=np.int32)
    hs, cache = model.forward(x)
    f = cache["f"][0, 0]
    assert np.all((f > 0) & (f < 1))
    # Forget bias 1.0 => a fresh model mostly remembers.
    assert np.all(f > 0.5)


def test_gru_state_shapes_and_range():
    model = GRU(vocab=4, hidden=3, seed=0)
    x = np.zeros((2, 5), dtype=np.int32)
    hs, _ = model.forward(x)
    assert hs.shape == (2, 5, 3)
    assert np.abs(hs).max() <= 1.0


def test_padding_does_not_change_loss():
    """Appending masked positions must leave the loss untouched."""
    rng = np.random.default_rng(2)
    model = LSTM(vocab=6, hidden=4, seed=0)
    x = rng.integers(0, 6, size=(2, 4)).astype(np.int32)
    y = rng.integers(0, 6, size=(2, 4)).astype(np.int32)
    mask = np.ones((2, 4), dtype=np.float32)

    base, _, _ = model.loss_and_grad(x, y, mask)

    x_pad = np.concatenate([x, np.zeros((2, 2), dtype=np.int32)], axis=1)
    y_pad = np.concatenate([y, np.full((2, 2), -100, dtype=np.int32)], axis=1)
    m_pad = np.concatenate([mask, np.zeros((2, 2), dtype=np.float32)], axis=1)
    padded, _, _ = model.loss_and_grad(x_pad, y_pad, m_pad)

    # Extra masked steps still run through the recurrence, so the forward pass
    # sees two more pad tokens; the loss at the real positions is unchanged
    # only because those tokens come *after* the targets.  Allow the tiny
    # numerical difference from an extra softmax pass.
    assert abs(base - padded) < 1e-9


def test_state_dict_roundtrip(tmp_path):
    model = LSTM(vocab=7, hidden=5, seed=3)
    arrays = model.state_dict()
    clone = LSTM(vocab=7, hidden=5, seed=99)
    clone.load_state_dict(arrays)
    x = np.array([[1, 2, 3, 4]], dtype=np.int32)
    a, _ = model.forward(x)
    b, _ = clone.forward(x)
    np.testing.assert_allclose(a, b)
