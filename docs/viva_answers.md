# Technical viva: answers without notes

Four questions from the study plan, answered the way I would answer them out
loud. Numbers are from this repository.

## 1. What does the LSTM cell state do?

It is the memory channel that the rest of the network edits instead of
overwrites. At each step the old cell state is multiplied by the forget gate,
the candidate is scaled by the input gate, and the two are added:

```
c_t = f_t * c_{t-1} + i_t * g_t
```

The important consequence is in the backward pass: `dc_t/dc_{t-1} = f_t`, so a
gradient travelling through the cell state is not multiplied by a weight matrix
or a squashed derivative at every step. That is what lets the LSTM carry credit
over spans where a vanilla RNN's gradient dies. The hidden state is a separate,
gated view: `h_t = o_t * tanh(c_t)`, and that is the part handed to the next
layer.

Measured here: clamping the forget gate to zero takes validation loss from 2.774
to 3.506 bits per character, so the memory path is doing real work at a span of
32 characters. Clamping it to one is worse than 0.5 — the gate is useful because
it is selective, not because it is open.

## 2. How does a GRU differ structurally from an LSTM?

It removes the cell state and one gate block. Three gates instead of four: an
update gate `z`, a reset gate `r`, and a candidate `n`, with

```
h_t = (1 - z_t) * n_t + z_t * h_{t-1}
n_t = tanh(Wx_n x_t + Wh_n (r_t * h_{t-1}) + b_n)
```

So the new hidden state is an interpolation between the old one and a candidate,
while the LSTM writes into a separate cell state and then filters it through an
output gate. The GRU has no additive memory path that bypasses a nonlinearity,
and its reset gate multiplies the recurrent projection only — that is why the
gradient for `Wh_n` uses `h_prevᵀ · (dn ⊙ r)`.

Parameter-wise, at hidden width H the GRU's recurrent block is 3H² against the
LSTM's 4H². In this project, hidden 64: 28,928 vs 37,184 total parameters. Over
three seeds the GRU scored 2.90–2.93 bpc against the LSTM's 2.98–3.00 and trained
about 2.4× faster, but that is at equal width, not equal parameters, and on 24k
characters — not enough to declare a winner.

## 3. Why is bidirectional context inappropriate for some real-time tasks?

Because the backward direction needs tokens that do not exist yet. At time `t`,
a streaming system has `x_0..x_t`; the backward state that a bidirectional model
was trained to use reads `x_T..x_t`. Waiting for the future is not a small
implementation detail — it is latency equal to the window length, and for a
causal language model it is impossible, since the future token is the output.

Measured here, on a task whose label is defined by what comes later: a matched
bidirectional LSTM scores 0.956 accuracy offline and 0.682 with the backward
scan truncated at the current position — the same weights, only the deployment
changed. Its recall on the actual positives falls from 0.891 to 0.378.

A second, blunter demonstration: a bidirectional encoder asked to predict the
next token while reading the whole window reaches 0.153 bits per character,
against 2.90 for causal models. It is not better; it is reading the target.

Bidirectionality is fine when the output is consumed after the sequence exists
(offline tagging, encoder side of a translation model) and wrong when the output
is consumed as the sequence arrives (live captioning, streaming NER, autoregressive
decoding).

## 4. Why is next-word prediction not enough to assess language quality?

Because it scores one local decision at a time and never checks whether the text
holds together. A model can be extremely good at `" the"` and still contradict
itself two sentences later, drift off topic, or repeat a phrase for 200 tokens —
none of that is visible in average log-loss over a 32-token window.

There are also ways to game it. A memorising model can quote the training text
and score well; the metric rewards the modal, safe continuation; and decoding
choices move perceived quality more than a 0.1 bpc difference does. In this
project, the same weights produce 39–43 character loops at temperature 0.3 and
more varied but less coherent text at temperature 1.0.

So the honest protocol is plural: held-out bpc against count-model baselines,
several seeds, fixed-seed samples at several temperatures, a repetition measure,
a copy-rate check against training data, and a human statement about what the
samples actually look like. Next-token loss is a necessary diagnostic, not a
verdict.
