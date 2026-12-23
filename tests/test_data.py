"""The alignment tests.  If these fail, nothing downstream means anything."""

from __future__ import annotations

import numpy as np

from seq_gates import data, metrics
from seq_gates.tagger import make_last_occurrence


def test_vocab_roundtrip_and_determinism():
    v1 = data.Vocab.from_text("banana")
    v2 = data.Vocab.from_text("banana")
    assert v1.itos == v2.itos
    assert v1.itos[:2] == [data.PAD, data.UNK]
    ids = v1.encode("banana")
    assert v1.decode(ids) == "banana"
    assert v1.size == len(set("banana")) + 2


def test_unknown_char_maps_to_unk():
    v = data.Vocab.from_text("abc")
    ids = v.encode("aZb")
    assert ids[1] == data.UNK_ID
    assert v.decode(ids) == "ab"


def test_split_is_contiguous_and_total():
    ids = np.arange(100)
    parts = data.split_ids(ids, (0.7, 0.2, 0.1))
    assert len(parts["train"]) == 70
    assert len(parts["val"]) == 20
    assert parts["test"][0] == 90
    assert len(np.concatenate(list(parts.values()))) == 100


def test_window_alignment_inside_window():
    ids = np.arange(10)
    w = data.build_windows(ids, block=4)
    assert w.x.shape == (3, 4)
    # y[t] is the next token, so y == x shifted left, except at the seam where
    # the last position of a window predicts the token after the window.
    np.testing.assert_array_equal(w.x[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(w.y[0], [1, 2, 3, 4])
    np.testing.assert_array_equal(w.x[1], [4, 5, 6, 7])
    np.testing.assert_array_equal(w.y[1], [5, 6, 7, 8])
    # Last window: 8,9 + two pads, and its final target has no successor.
    np.testing.assert_array_equal(w.x[2], [8, 9, 0, 0])
    np.testing.assert_array_equal(w.y[2], [9, -100, -100, -100])
    np.testing.assert_array_equal(w.mask[2], [1.0, 0.0, 0.0, 0.0])


def test_padding_is_never_a_target():
    # Start at 1 so that PAD_ID (0) cannot collide with a real token.
    ids = np.arange(1, 12)
    w = data.build_windows(ids, block=4, stride=4)
    assert np.any(w.x == data.PAD_ID)
    assert not np.any((w.x == data.PAD_ID) & (w.y != data.IGNORE))
    assert np.all(w.mask[w.y == data.IGNORE] == 0)
    # Masks are a prefix: every real position precedes every padded one.
    for row in w.mask:
        assert list(row) == sorted(row, reverse=True)


def test_windows_cover_all_targets_without_overlap():
    ids = np.arange(17)
    w = data.build_windows(ids, block=4, stride=4)
    targets = [int(t) for row, m in zip(w.y, w.mask) for t, k in zip(row, m) if k > 0]
    assert targets == list(range(1, 17))


def test_iter_batches_is_a_partition():
    ids = np.arange(50)
    w = data.build_windows(ids, block=5)
    rng = np.random.default_rng(0)
    seen = 0
    for x, y, m in data.iter_batches(w, batch_size=3, rng=rng):
        assert x.shape == y.shape == m.shape
        seen += len(x)
    assert seen == len(w)


def test_last_occurrence_labels_are_correct():
    w = make_last_occurrence(n_seq=50, length=8, n_symbols=3, seed=0)
    x, y = w.x, w.y
    for row in range(len(x)):
        for i in range(x.shape[1]):
            expected = int(x[row, i] not in x[row, i + 1 :])
            assert y[row, i] == expected
    # The final position is always a last occurrence by construction.
    assert np.all(y[:, -1] == 1)


def test_majority_baseline_matches_hand_count():
    y = np.array([[1] * 7 + [0] * 3])
    mask = np.ones_like(y)
    assert metrics.majority_baseline(y, mask) == 0.7


def test_longest_repeat_finds_a_repeated_phrase():
    n, s = metrics.longest_repeat("abcXYabcXYz")
    assert n == 5
    assert s in {"abcXY", "bcXYa"}
