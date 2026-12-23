"""Small gated sequence models, written out by hand in NumPy.

Day 16 is about gates and about what happens when you are allowed to look
forward in a sequence.  So the LSTM and the GRU are implemented here rather
than imported: every gate is visible, every gradient is derived by hand, and
the bidirectional experiments reuse the same cell in both directions.

Layout:

* ``data``    -- character vocabulary, next-token windows, padding masks
* ``lstm``    -- LSTM cell, full-window forward pass, BPTT
* ``gru``     -- GRU cell, same interface
* ``train``   -- masked cross-entropy, Adam, clipping, the training loop
* ``metrics`` -- perplexity / bits-per-char, diversity, memorisation checks
* ``baselines`` -- unigram and interpolated n-gram models
* ``tagger``  -- unidirectional vs bidirectional labelling, incl. a leaky LM
* ``sampling``-- temperature / top-k generation
"""

from . import data, metrics, baselines, sampling, tagger
from .lstm import LSTM
from .gru import GRU
from .train import TrainConfig, train_lm, evaluate_lm

__all__ = [
    "LSTM",
    "GRU",
    "TrainConfig",
    "train_lm",
    "evaluate_lm",
    "data",
    "metrics",
    "baselines",
    "sampling",
    "tagger",
]
