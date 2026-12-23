"""Masked next-token training: Adam, global-norm clipping, honest validation.

Only two things here are non-standard:

* the loss is masked, so the padded tail of the last window contributes
  nothing (`mask` rides along with every batch);
* gradient clipping reports the pre-clip norm, which is worth logging.  A norm
  that explodes on epoch 3 and never comes down is the early warning that the
  learning rate is wrong, and it is invisible if you only print the loss.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import data
from .nn import Adam, clip_grads, count_params
from .lstm import LSTM
from .gru import GRU


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-3
    clip_norm: float = 1.0
    seed: int = 0
    eval_every: int = 1
    patience: int = 0  # 0 disables early stopping
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


@dataclass
class History:
    epoch: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    grad_norm: list[float] = field(default_factory=list)
    clip_events: list[int] = field(default_factory=list)
    seconds: float = 0.0
    best_epoch: int = 0
    best_val_loss: float = float("nan")
    stopped_early: bool = False


def build_model(arch: str, vocab: int, hidden: int, seed: int):
    if arch == "lstm":
        return LSTM(vocab, hidden=hidden, seed=seed)
    if arch == "gru":
        return GRU(vocab, hidden=hidden, seed=seed)
    raise ValueError(f"unknown arch {arch!r}")


def evaluate_lm(model, windows: data.Windows, batch_size: int = 128) -> dict:
    """Token-weighted loss / accuracy / bits-per-character on a split."""
    total_nll = 0.0
    total_tokens = 0.0
    correct = 0.0
    rng = np.random.default_rng(0)
    for x, y, mask in data.iter_batches(windows, batch_size, rng, shuffle=False):
        hs, _ = model.forward(x)
        logits = model.readout(hs)
        logp = logits - logits.max(axis=-1, keepdims=True)
        logp = logp - np.log(np.exp(logp).sum(axis=-1, keepdims=True))
        valid = (mask > 0) & (y >= 0)
        safe_y = np.where(valid, y, 0)
        picked = np.take_along_axis(logp, safe_y[..., None], axis=-1)[..., 0]
        total_nll += float(-picked[valid].sum())
        total_tokens += float(valid.sum())
        correct += float((logits.argmax(-1)[valid] == y[valid]).sum())
    mean_nll = total_nll / max(total_tokens, 1.0)
    return {
        "loss": mean_nll,
        "ppl": float(np.exp(mean_nll)),
        "bpc": float(mean_nll / np.log(2)),
        "acc": correct / max(total_tokens, 1.0),
        "tokens": int(total_tokens),
    }


def train_lm(
    model,
    train_w: data.Windows,
    val_w: data.Windows,
    cfg: TrainConfig,
    verbose: bool = True,
) -> History:
    rng = np.random.default_rng(cfg.seed)
    adam = Adam(model.params(), lr=cfg.lr, beta1=cfg.beta1, beta2=cfg.beta2, eps=cfg.eps)
    hist = History()
    t0 = time.perf_counter()
    best: dict[str, np.ndarray] | None = None
    best_val = float("inf")
    since_best = 0

    for epoch in range(1, cfg.epochs + 1):
        batch_losses: list[float] = []
        batch_accs: list[float] = []
        norms: list[float] = []
        for x, y, mask in data.iter_batches(train_w, cfg.batch_size, rng, shuffle=True):
            loss, grads, info = model.loss_and_grad(x, y, mask)
            norm, clipped = clip_grads(grads, cfg.clip_norm)
            adam.step(model.params(), grads)
            batch_losses.append(loss)
            batch_accs.append(info["acc"])
            norms.append(norm)
            if clipped and len(hist.clip_events) < 1000:
                hist.clip_events.append(epoch)

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            val = evaluate_lm(model, val_w)
            hist.epoch.append(epoch)
            hist.train_loss.append(float(np.mean(batch_losses)))
            hist.train_acc.append(float(np.mean(batch_accs)))
            hist.val_loss.append(val["loss"])
            hist.val_acc.append(val["acc"])
            hist.grad_norm.append(float(np.mean(norms)))
            if verbose:
                print(
                    f"  epoch {epoch:02d} | train {np.mean(batch_losses):.3f} | "
                    f"val {val['loss']:.3f} ({val['bpc']:.3f} bpc) | "
                    f"val acc {val['acc']:.3f} | |g| {np.mean(norms):.2f}",
                    flush=True,
                )

            # Early stopping on validation loss, with the weights restored
            # afterwards.  Without the restore, "best epoch" would be a claim
            # about a model that is no longer the one on disk.
            if val["loss"] < best_val - 1e-4:
                best_val = val["loss"]
                hist.best_epoch = epoch
                best = {k: v.copy() for k, v in model.params().items()}
                since_best = 0
            else:
                since_best += 1
                if cfg.patience and since_best >= cfg.patience:
                    hist.stopped_early = True
                    if verbose:
                        print(f"  early stop at epoch {epoch} (best {hist.best_epoch})", flush=True)
                    break

    if best is not None:
        hist.best_val_loss = best_val
        for k, v in best.items():
            model.params()[k][...] = v
    hist.seconds = time.perf_counter() - t0
    return hist


def history_to_rows(hist: History, arch: str, seed: int) -> list[dict]:
    return [
        {
            "arch": arch,
            "seed": seed,
            "epoch": e,
            "train_loss": tl,
            "train_acc": ta,
            "val_loss": vl,
            "val_acc": va,
            "grad_norm": gn,
            "seconds": hist.seconds,
        }
        for e, tl, ta, vl, va, gn in zip(
            hist.epoch,
            hist.train_loss,
            hist.train_acc,
            hist.val_loss,
            hist.val_acc,
            hist.grad_norm,
        )
    ]


def save_run(model, cfg: TrainConfig, path_stem: str | Path, extra: dict | None = None) -> dict:
    """Write weights (.npz) and a readable config (.json) next to them."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **model.state_dict())
    meta = {
        "config": model.config(),
        "train": cfg.__dict__,
        "params": count_params(model.params()),
        **(extra or {}),
    }
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_run(stem: str | Path):
    stem = Path(stem)
    meta = json.loads(stem.with_suffix(".json").read_text())
    model = build_model(meta["config"]["arch"], meta["config"]["vocab"], meta["config"]["hidden"], 0)
    with np.load(stem.with_suffix(".npz")) as arrays:
        model.load_state_dict({k: arrays[k] for k in arrays.files})
    return model, meta
