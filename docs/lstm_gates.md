# LSTM: what the gates are for

Study block, 60 minutes. Required output: explain the purpose of the gates.

## The one-paragraph version

An LSTM keeps two vectors between steps: a hidden state `h` that is also the
output, and a cell state `c` that is private memory. Three sigmoid gates decide
how that memory is edited: the forget gate scales the old cell state down, the
input gate scales a new candidate before it is written in, and the output gate
decides how much of the cell state is exposed as `h`. A fourth, non-gated
quantity produces the candidate itself with `tanh`. Everything else in the cell
is multiplication and addition.

## The equations, and where each gate acts

```
i_t = sigma(Wx_i x_t + Wh_i h_{t-1} + b_i)      input gate    how much to write
f_t = sigma(Wx_f x_t + Wh_f h_{t-1} + b_f)      forget gate   how much to keep
o_t = sigma(Wx_o x_t + Wh_o h_{t-1} + b_o)      output gate   how much to reveal
g_t = tanh (Wx_g x_t + Wh_g h_{t-1} + b_g)      candidate     what could be written

c_t = f_t * c_{t-1} + i_t * g_t
h_t = o_t * tanh(c_t)
```

Sigmoid outputs sit in (0, 1), so a gate is a soft switch. `f = 0` erases, `f = 1`
copies, and the useful range is in between; `i = 0` ignores the candidate.

## Why the cell state is the interesting part

Backprop through the cell state multiplies by `f_t` at each step and nothing
else: `dc_t/dc_{t-1} = f_t`. There is no weight matrix and no tanh derivative in
that path. A vanilla RNN multiplies the gradient by `W_h^T` and
`(1 - tanh^2)` at every step, which is how Day 15's model lost its credit at lag
32. The LSTM's memory path can hold a gradient near 1 for as long as the forget
gate stays near 1, and it can decide per dimension to forget instead of being
forced to decay everything.

The hidden state still passes through `tanh` and the output gate, so the
*output* path is not gradient-free. The cell state is the shortcut, not a
miracle.

## Forget bias 1.0, and the claim it was supposed to support

`LSTM.__init__` sets the forget bias to 1.0, so a fresh model starts at
`f ~ 0.73` rather than 0.5. The usual argument: without it, long-range credit
arrives at the cell already halved several times before the model learns that
remembering is useful.

I believed that, wrote it into the code, and then measured it
(`scripts/forget_bias_experiment.py`, two seeds, identical data). The argument
did not survive:

| epochs | bias 1.0 (val bpc) | bias 0.0 (val bpc) |
|---|---|---|
| 8 | 3.751 | **3.583** |
| 40 | 2.938 | **2.863** |
| 100 | **2.774** | 2.781 |

At short budgets the zero bias is clearly better, and at 100 epochs the two are
tied to within seed noise (2.774 vs 2.781; the individual seeds cross over).
The folk wisdom probably comes from much longer sequences than 32 characters,
where the early-steps penalty actually accumulates. Here it does not. I left the
bias at 1.0 for the main runs because the final difference is negligible and
changing it now would invalidate the comparison with the GRU — but the honest
summary is "unproven at this scale", not "standard practice, therefore
helpful".

## The gates after training, measured

Mean activation over the test split, seed 0 (from `results/gate_stats.csv`):

| gate | mean | mean abs gradient |
|---|---|---|
| input | 0.790 | 0.00034 |
| forget | 0.790 | 0.00093 |
| output | 0.547 | 0.00187 |
| candidate (abs) | 0.845 | 0.00221 |
| cell state (abs) | 3.741 | — |

All four gate blocks receive gradient, and the candidate block receives the
most. The forget gate sits at 0.79 on average, so the model chose to keep about
four fifths of its memory per step and forget the rest. Not the 0.999 a
"long memory" story would predict.

## Clamping a gate: what the gate is doing, numerically

Evaluation-only experiment on the trained LSTM (validation split, seed 0). Clamp
one gate to a constant and leave the weights alone:

| variant | val bpc | val accuracy |
|---|---|---|
| as trained | 2.774 | 0.463 |
| forget = 1.0 | 4.836 | 0.242 |
| forget = 0.5 | 2.994 | 0.418 |
| forget = 0.0 | 3.506 | 0.322 |
| input = 0.0 | 5.691 | 0.161 |
| output = 1.0 | 7.559 | 0.082 |
| candidate = 0.0 | 5.691 | 0.161 |

Three readings, in increasing order of surprise:

1. **Input = 0 and candidate = 0 both collapse to 5.691 bpc.** With nothing
   written, `c` stays at its zero initial value and `h = 0`, so the readout
   reduces to its bias term. Two different ablations landing on the same number
   is a useful sanity check that the gate wiring is what I think it is. Note
   that 5.69 is *worse* than the unigram model's 4.45 bpc: the bias was trained
   while `h` was doing the work, so it never became a marginal estimate.
2. **Forget = 0 costs 0.73 bpc** (2.774 → 3.506). With no memory of the previous
   step, the model is close to a context-free character model that reads only
   the current token. That is the gate doing real work.
3. **Forget = 1 is worse than forget = 0.5.** Forcing perfect retention hurts:
   the cell state grows without bound, tanh saturates, and the learned
   input/output balance no longer matches. "More memory" is not automatically
   better; the gate is useful because it is *selective*, not because it is open.

The output-gate clamp is the most destructive (7.56 bpc, worse than guessing
uniformly at 6.0). Exposing the raw cell state, whose mean absolute value is
3.74, pushes the logits far outside the range the readout was trained on. The
output gate's job is not decoration; it is the only thing keeping `h` in the
domain the next layer expects.

## Common wrong statements, and the correction

* *"The forget gate decides what to forget."* Its output multiplies the **old**
  cell state, so it decides what to **keep**. Those are the same thing only if
  you are consistent about the reference point; the confusion shows up the
  moment you try to reason about gradients.
* *"The cell state is the long-term memory and the hidden state is the
  short-term memory."* Both are computed at every step from the previous step.
  The cell state is the additive path; the hidden state is a gated, squashed
  view of it. Calling one short-term invites the belief that `h` resets.
* *"Gates are interpretable."* The mean forget value being 0.79 does not mean
  dimension 12 keeps a pronoun for eight steps. The gate vector is a per-step,
  per-unit multiplier learned end to end; the ablation shows it matters, not
  what it stores.
