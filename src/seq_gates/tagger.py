"""Bidirectional vs unidirectional labelling, and a deliberately leaky LM.

The tagging task: each position gets label 1 if its symbol does **not** appear
again later in the window.  That label is defined by information to the right,
which makes it a clean test of what bidirectionality buys and what it costs:

* a forward-only model cannot see whether a symbol returns, so the best it can
  do is track what has been seen and exploit position (the last position is
  always a last occurrence);
* a bidirectional model reads the rest of the window and should approach
  ceiling;
* the same bidirectional model deployed causally (backward pass truncated at
  the current position, which is what a streaming service would have to do)
  loses that advantage immediately.  The gap between offline and streaming
  accuracy is the price of training on future information.

:class:`Tagger` is also used for a second, blunter demonstration: point a
bidirectional encoder at next-token data and let it predict ``x[t+1]``, which is
sitting right there in its input.  The loss goes to zero and means nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import data
from .lstm import LSTM
from .nn import Adam, clip_grads, masked_cross_entropy


def make_last_occurrence(
    n_seq: int, length: int, n_symbols: int, seed: int = 0
) -> data.Windows:
    """Synthetic windows where label 1 means "last time this symbol appears"."""
    if length < 2:
        raise ValueError("length must be at least 2")
    rng = np.random.default_rng(seed)
    x = rng.integers(0, n_symbols, size=(n_seq, length), dtype=np.int32)
    y = np.zeros_like(x)
    for i in range(length):
        later = x[:, i + 1 :] == x[:, i : i + 1]
        y[:, i] = (~later.any(axis=1)).astype(np.int32)
    mask = np.ones_like(x, dtype=np.float32)
    return data.Windows(x=x, y=y, mask=mask)


class Tagger:
    """LSTM encoder (one or two directions) plus a per-position linear head."""

    def __init__(
        self,
        vocab: int,
        hidden: int = 48,
        n_classes: int = 2,
        bidirectional: bool = True,
        seed: int = 0,
    ) -> None:
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.n_classes = int(n_classes)
        self.bidirectional = bool(bidirectional)
        self.fwd = LSTM(vocab, hidden=hidden, seed=seed)
        self.bwd = LSTM(vocab, hidden=hidden, seed=seed + 7919) if bidirectional else None
        width = hidden * (2 if bidirectional else 1)
        rng = np.random.default_rng(seed + 13)
        self.Wy = rng.normal(0.0, 1.0 / np.sqrt(width), size=(width, n_classes))
        self.by = np.zeros(n_classes)

    # -- plumbing -----------------------------------------------------------
    def cells(self) -> dict[str, LSTM]:
        out = {"f": self.fwd}
        if self.bwd is not None:
            out["b"] = self.bwd
        return out

    def params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name, cell in self.cells().items():
            # Only the recurrent part of each cell; the cell's own LM readout is
            # unused here and would otherwise sit in the optimiser with no
            # gradient.
            for k in ("Wx", "Wh", "b"):
                out[f"{name}.{k}"] = cell.params()[k]
        out["Wy"] = self.Wy
        out["by"] = self.by
        return out

    def config(self) -> dict:
        return {
            "arch": "bilstm" if self.bidirectional else "lstm",
            "vocab": self.vocab,
            "hidden": self.hidden,
            "n_classes": self.n_classes,
        }

    # -- forward / backward -------------------------------------------------
    def features(self, x: np.ndarray):
        hf, cache_f = self.fwd.forward(x)
        caches = {"f": cache_f}
        if self.bwd is None:
            return hf, caches
        hb_rev, cache_b = self.bwd.forward(x[:, ::-1])
        caches["b"] = cache_b
        return np.concatenate([hf, hb_rev[:, ::-1]], axis=-1), caches

    def features_streaming(self, x: np.ndarray):
        """Backward direction restricted to tokens already seen.

        This is what a bidirectional tagger has to fall back to when the label
        is needed *now* and later tokens do not exist yet.  The backward scan
        for position t starts at t and walks left, so it can only ever see the
        prefix.
        """
        hf, cache_f = self.fwd.forward(x)
        if self.bwd is None:
            return hf, {"f": cache_f}
        b, t, h = hf.shape
        hb = np.empty((b, t, h))
        for step in range(t):
            prefix = x[:, : step + 1][:, ::-1]
            hs, _ = self.bwd.forward(prefix)
            hb[:, step] = hs[:, -1]
        return np.concatenate([hf, hb], axis=-1), {"f": cache_f}

    def logits_from(self, feats: np.ndarray) -> np.ndarray:
        return feats @ self.Wy + self.by

    def predict(self, x: np.ndarray, streaming: bool = False) -> np.ndarray:
        feats = self.features_streaming(x)[0] if streaming else self.features(x)[0]
        return self.logits_from(feats).argmax(axis=-1)

    def loss_and_grad(self, x: np.ndarray, y: np.ndarray, mask: np.ndarray):
        feats, caches = self.features(x)
        logits = self.logits_from(feats)
        loss, dlogits, probs = masked_cross_entropy(logits, y, mask)

        flat = dlogits.reshape(-1, self.n_classes)
        dWy = feats.reshape(-1, feats.shape[-1]).T @ flat
        dby = flat.sum(axis=0)
        dfeats = dlogits @ self.Wy.T

        grads: dict[str, np.ndarray] = {"Wy": dWy, "by": dby}
        h = self.hidden
        d_f = dfeats[..., :h]
        cell_grads = self.fwd.backward(caches["f"], d_f)
        for k, v in cell_grads.items():
            grads[f"f.{k}"] = v
        if self.bwd is not None:
            d_b = dfeats[..., h:][:, ::-1]
            cell_grads = self.bwd.backward(caches["b"], d_b)
            for k, v in cell_grads.items():
                grads[f"b.{k}"] = v

        pred = probs.argmax(axis=-1)
        valid = mask > 0
        acc = float((pred[valid] == y[valid]).mean()) if valid.any() else float("nan")
        return loss, grads, {"probs": probs, "acc": acc}

    # -- persistence --------------------------------------------------------
    def state_dict(self) -> dict[str, np.ndarray]:
        return {f"p_{k}": v for k, v in self.params().items()}

    def load_state_dict(self, arrays: dict[str, np.ndarray]) -> None:
        for k, p in self.params().items():
            p[...] = arrays[f"p_{k}"]


@dataclass
class TaggerConfig:
    epochs: int = 8
    batch_size: int = 64
    lr: float = 5e-3
    clip_norm: float = 1.0
    seed: int = 0


def train_tagger(model: Tagger, train_w, val_w, cfg: TaggerConfig, verbose: bool = True) -> dict:
    rng = np.random.default_rng(cfg.seed)
    adam = Adam(model.params(), lr=cfg.lr)
    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "clip": []}
    for epoch in range(1, cfg.epochs + 1):
        losses, accs, clips = [], [], 0
        for x, y, mask in data.iter_batches(train_w, cfg.batch_size, rng, shuffle=True):
            loss, grads, info = model.loss_and_grad(x, y, mask)
            _, clipped = clip_grads(grads, cfg.clip_norm)
            clips += int(clipped)
            adam.step(model.params(), grads)
            losses.append(loss)
            accs.append(info["acc"])
        val = evaluate_tagger(model, val_w)
        history["epoch"].append(epoch)
        history["train_loss"].append(float(np.mean(losses)))
        history["train_acc"].append(float(np.mean(accs)))
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["clip"].append(clips)
        if verbose:
            print(
                f"  epoch {epoch:02d} | train loss {np.mean(losses):.4f} acc {np.mean(accs):.3f} "
                f"| val acc {val['acc']:.3f} | clipped batches {clips}",
                flush=True,
            )
    return history


def evaluate_tagger(model: Tagger, windows, streaming: bool = False, batch_size: int = 256) -> dict:
    preds = []
    total_nll, total = 0.0, 0.0
    for i in range(0, len(windows), batch_size):
        x = windows.x[i : i + batch_size]
        y = windows.y[i : i + batch_size]
        mask = windows.mask[i : i + batch_size]
        if streaming:
            feats, _ = model.features_streaming(x)
        else:
            feats, _ = model.features(x)
        logits = model.logits_from(feats)
        logp = logits - logits.max(axis=-1, keepdims=True)
        logp = logp - np.log(np.exp(logp).sum(axis=-1, keepdims=True))
        valid = mask > 0
        safe_y = np.where(valid, y, 0)
        picked = np.take_along_axis(logp, safe_y[..., None], axis=-1)[..., 0]
        total_nll += float(-picked[valid].sum())
        total += float(valid.sum())
        preds.append(logits.argmax(axis=-1))
    pred = np.concatenate(preds)
    y = windows.y
    mask = windows.mask > 0
    acc = float((pred[mask] == y[mask]).mean())
    # Per-position accuracy shows where the information actually is: a
    # bidirectional model is strong at the start, a causal one only near the end.
    per_pos = [float((pred[:, j][mask[:, j]] == y[:, j][mask[:, j]]).mean()) for j in range(y.shape[1])]
    # Accuracy alone flatters a model here: positives (last occurrences) are a
    # third of positions and cluster at the end.  Recall on that minority class
    # is where a forward-only model actually breaks.
    tp = float(((pred == 1) & (y == 1) & mask).sum())
    fp = float(((pred == 1) & (y == 0) & mask).sum())
    fn = float(((pred == 0) & (y == 1) & mask).sum())
    recall = tp / max(tp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    return {
        "acc": acc,
        "loss": total_nll / max(total, 1.0),
        "per_position": per_pos,
        "pos_recall": recall,
        "pos_precision": precision,
    }


def accuracy_by_bucket(per_position: list[float], n_buckets: int = 3) -> list[float]:
    t = len(per_position)
    edges = np.linspace(0, t, n_buckets + 1).astype(int)
    return [float(np.mean(per_position[edges[i] : edges[i + 1]])) for i in range(n_buckets)]
