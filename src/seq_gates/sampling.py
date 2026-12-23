"""Temperature and top-k sampling for the character LM.

Sampling from a softmax is fine; pretending the sampled text is a metric is not.
The knobs are here so the report can show what each one actually changes:
temperature reshapes the distribution, top-k removes the tail, and neither adds
knowledge the model lacks.
"""

from __future__ import annotations

import numpy as np

from .nn import softmax


def next_token_probs(model, ids: list[int], temperature: float = 1.0, top_k: int | None = None) -> np.ndarray:
    """Distribution for the token after ``ids`` (no sampling)."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    block = getattr(model, "block", None) or 64
    window = np.array([ids[-block:]], dtype=np.int32)
    hs, _ = model.forward(window)
    logits = model.readout(hs[:, -1])[0].astype(np.float64)
    if top_k is not None and 0 < top_k < len(logits):
        cutoff = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits >= cutoff, logits, -np.inf)
    return softmax(logits / temperature)


def generate(
    model,
    vocab,
    prompt: str = " ",
    n_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = None,
    seed: int = 0,
) -> str:
    """Sample a continuation.  The prompt is always included in the output."""
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in vocab.encode(prompt)]
    if not ids:
        ids = [int(vocab.stoi[" "])] if " " in vocab.stoi else [1]
    for _ in range(n_tokens):
        probs = next_token_probs(model, ids, temperature, top_k)
        nxt = int(rng.choice(len(probs), p=probs / probs.sum()))
        ids.append(nxt)
    return vocab.decode(ids)
