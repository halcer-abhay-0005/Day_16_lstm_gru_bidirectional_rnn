# GRU vs LSTM: the comparison without a winner

Study block, 60 minutes. Required output: compare design trade-offs without
claiming one is always better.

## Structure

The GRU drops the cell state and merges the input and forget gates into a single
update gate. In the PyTorch convention used in `src/seq_gates/gru.py`:

```
z_t = sigma(Wx_z x_t + Wh_z h_{t-1} + b_z)          update gate
r_t = sigma(Wx_r x_t + Wh_r h_{t-1} + b_r)          reset gate
n_t = tanh (Wx_n x_t + Wh_n (r_t * h_{t-1}) + b_n)  candidate
h_t = (1 - z_t) * n_t + z_t * h_{t-1}
```

| | LSTM | GRU |
|---|---|---|
| state vectors | `h`, `c` | `h` only |
| gate blocks | 4 (`i`, `f`, `o`, candidate) | 3 (`z`, `r`, candidate) |
| recurrent params at width H | `4H² + 4H` | `3H² + 3H` |
| what the write gate does | writes to `c`, then `h` is a filtered view | the update gate interpolates between old `h` and candidate directly |
| gradient shortcut | additive cell-state path, `dc/dc_prev = f` | multiplicative mix `h_t = z h_{t-1} + ...`, no separate additive path |
| reset gate | — | multiplies the *recurrent* projection of the candidate |

Two details that are easy to get wrong when re-implementing from memory:

1. The reset gate is applied to `h Wh_n`, not to the candidate's input
   projection. That is why the backward pass for `Wh_n` uses
   `h_prevᵀ · (dn ⊙ r)` rather than `h_prevᵀ · dn`.
2. `h_t = (1 - z) n + z h_prev` means `z` close to 1 *keeps* the old state. In
   this trained model the update gate averages 0.069, so it keeps about 93% of
   the previous hidden state per step. The gate name reads backwards from what
   people expect ("update" suggests writing new content); check the convention
   before quoting a number.

## What happened here

Same corpus, same window (T=32), same optimiser, same seed range, same hidden
size 64, same gradient clip. Three seeds each (`results/lm_runs.csv`):

| | params | best epoch | val bpc (3 seeds) | test bpc (3 seeds) | seconds |
|---|---|---|---|---|---|
| LSTM | 37,184 | 76 / 80 / 85 | 2.776 / 2.774 / 2.812 | 2.976 / 2.983 / 3.000 | 24–27 |
| GRU | 28,928 | 34 / 39 / 37 | 2.736 / 2.762 / 2.728 | 2.932 / 2.913 / 2.904 | 10–11 |

The GRU won this comparison on every seed by about 0.07 bpc on test, with 22%
fewer parameters and roughly 2.4× faster epochs. It also converged in less than
half as many epochs. On this corpus, at this scale, the GRU is the better
engineering choice.

That result is narrower than it looks. What the table does **not** say:

* **Equal hidden size is not equal capacity or equal compute.** The GRU has one
  fewer gate block. The honest equal-parameter comparison would give the GRU
  width ≈ 64·√(4/3) ≈ 74 and retrain. I did not run that, so "GRU is better" is
  really "GRU is better at width 64 on 24k characters".
* **A 0.07 bpc gap is small relative to seed spread.** GRU test bpc ranges over
  0.028, LSTM over 0.024, and the gap between means is 0.07. It is consistent
  across seeds, so I believe the direction, but it is not a chasm.
* **Three seeds is not a distribution.** No confidence interval is claimed; the
  per-seed values are printed so a reader can see the spread rather than trust a
  mean.
* **The corpus is 24k characters of one 1895 novella.** Long-range structure,
  long documents, and anything with thousands of steps per sequence are absent.
  The cell state's advantage is supposed to appear exactly there, which is the
  test this exercise does not run.

## The trade-off in words

* **Parameters and speed.** The GRU is cheaper per unit of hidden width. On
  small data and small models that translates directly into faster experiments
  and fewer parameters to regularise.
* **Memory path.** The LSTM's cell state gives gradients an additive route that
  does not pass through a squashing function. If a task needs information held
  across very long spans, the LSTM's design is the more direct answer, and the
  usual claim is that it degrades more gracefully as the span grows. My data
  cannot confirm or refute that; sequence spans here are 32 characters.
* **Fewer gates, fewer failure modes.** Three gate blocks mean fewer places for
  an initialisation to go wrong. The GRU also reached its best validation loss
  earlier and then overfit, which is a data-size problem, not a gate problem.
* **Tooling reality.** Both are one `nn.LSTM`/`nn.GRU` call away in a framework,
  both are supported by ONNX and mobile runtimes, and the performance difference
  at these sizes is dominated by batch size and sequence layout rather than by
  the cell.

## When I would pick which

* Sequence labelling or translation with plenty of data: try both, pick on
  validation, and use parameter-matched widths rather than equal hidden sizes.
* Tight latency or on-device inference with a small model: start with the GRU.
* Very long sequences where the gradient path is the suspected bottleneck: start
  with the LSTM, and consider a gate ablation (as in `docs/lstm_gates.md`)
  before believing the memory story.
* Anything where someone insists one is universally better: ask for the
  parameter count, the sequence length, and the seed spread. The claim usually
  dissolves.
