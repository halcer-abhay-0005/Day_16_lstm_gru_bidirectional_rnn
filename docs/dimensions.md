# Tensor shapes and parameter counts

Concrete numbers from this repo: batch `B = 32`, window `T = 32`, hidden
`H = 64`, character vocabulary `V = 64` (62 characters + `<pad>` + `<unk>`).

## Character LM

| tensor | shape | note |
|---|---|---|
| `ids` | (32, 32) | token ids, one row per window |
| `xw = Wx[ids]` | (32, 32, 256) | gathered embedding, equals one-hot matmul |
| gate pre-activations `z` | (32, 256) per step | `xw[:,t] + h @ Wh + b` |
| `i, f, o, g` | (32, 64) per step | gate outputs after sigmoid / tanh |
| `c`, `h` | (32, 64) per step | state vectors |
| `hs` | (32, 32, 64) | one hidden state per position |
| `logits` | (32, 32, 64) | readout at every position, many-to-many |
| `mask`, `y` | (32, 32) | target ids and validity |

One window therefore contributes up to 32 losses. The loss is the mean over the
`B·T` valid positions, which is why the gradient on `dlogits` is divided by
`B·T` (minus pads) before backprop.

## Backward pass

| gradient | shape | how it is formed |
|---|---|---|
| `dlogits` | (32, 32, 64) | `softmax - onehot`, masked, scaled |
| `dhs` | (32, 32, 64) | `dlogits @ Wy.T` (plus future step contributions inside BPTT) |
| `dWh` | (64, 256) | sum over steps of `h_prev.T @ dz` |
| `db` | (256,) | sum over batch and steps |
| `dWx` | (64, 256) | `np.add.at` scatter of `dz` into the rows of the observed ids |
| `dWy` | (64, 64) | `hs_flat.T @ dlogits_flat` |
| `dby` | (64,) | sum over positions |

The `np.add.at` scatter is worth pausing on: several positions in a batch share
a token id, so their gradients must *accumulate*, not overwrite. Plain fancy
indexing with `+=` silently drops duplicates and trains slower for reasons that
are very hard to see.

## Parameter counts, checked by hand

LSTM:

```
Wx  V·4H = 64·256 = 16,384
Wh  H·4H = 64·256 = 16,384
b      4H =        256
Wy  H·V  = 64·64 =  4,096
by      V =          64
                  ------
                   37,184   (matches results/lm_runs.csv)
```

GRU:

```
Wx  V·3H = 12,288
Wh  H·3H = 12,288
b      3H =    192
Wy       =   4,096
by       =      64
            ------
            28,928          (matches)
```

The GRU is 22% smaller. At matched parameters its width would be
`64·sqrt(4/3) ≈ 74`.

## Bidirectional tagger

| model | cell widths | params |
|---|---|---|
| forward, H=48 | 1 × 48 | 11,042 |
| BiLSTM, H=34 | 2 × 34 | 11,834 |
| BiLSTM, H=48 | 2 × 48 | 22,082 |
| leaky next-token BiLSTM, H=32, V=64 | 2 × 32 | 28,992 |

For the tagger, features are `(32, 24, 68)` for the matched model (two directions
of 34) and the readout maps 68 → 2 classes. For the leaky LM the same encoder
maps 64 → 64 tokens; that wider readout is where most of its parameters go.

## Sanity checks worth running before trusting a shape

* `hs.shape == (B, T, H)` and `logits.shape == (B, T, V)` — if either is
  `(T, B, ...)`, the batch and time axes are transposed and everything still
  "runs".
* `mask.sum()` equals the number of real next-token pairs, not `N·T`.
* After one backward pass, `dWx.shape == Wx.shape` for every parameter, and no
  gradient is NaN (a single `-100` index into the embedding table will produce
  one).
* Numeric vs analytic gradient on a handful of entries — `tests/test_models.py`
  does this and caught a real sign/transpose bug in the GRU's reset path.
