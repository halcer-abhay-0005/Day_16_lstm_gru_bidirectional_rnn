# Bidirectional RNNs: when the future is context and when it is a leak

Study block, 60 minutes. Required output: identify future-information leakage
risks.

## Mechanics

A bidirectional layer runs two independent recurrences over the same sequence:
one left to right, one right to left. For position `t` it concatenates the
forward state (which has read `x_0..x_t`) with the backward state (which has read
`x_T..x_t`) and feeds the pair to a small classifier. The result is a per-position
representation that summarises the whole window around `t`, not just its past.

Costs, stated plainly:

* twice the recurrent parameters and roughly twice the compute per direction;
* the backward pass cannot produce its first state until the whole sequence has
  arrived, so the output for position 0 is only available after token `T-1`;
* the representation at `t` changes if tokens *after* `t` change. That last
  property is the one that turns from feature to bug depending on deployment.

## The labelling task used here

`make_last_occurrence` builds windows of 24 symbols from an 8-symbol alphabet.
The label at position `t` is 1 when that symbol **does not appear again** later
in the window. It is a clean test of right-context dependence: you cannot know
the answer at `t` from `x_0..x_t` alone, ever. 31.9% of positives, so always
predicting "not last" scores 0.681.

Models: forward LSTM (11,042 parameters), bidirectional LSTM at hidden 34
(11,834 params, roughly matched), and a wider bidirectional LSTM at hidden 48
(22,082 params) as a ceiling. Fifteen epochs, same data, same seed.

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| forward LSTM | 11,042 | 0.798 | 0.578 | 0.798 | 0.578 |
| BiLSTM (matched) | 11,834 | **0.956** | **0.891** | 0.682 | 0.378 |
| BiLSTM (wide) | 22,082 | **1.000** | **0.999** | 0.656 | 0.354 |

The forward model's accuracy looks almost reasonable — until you look at the
minority class it is supposed to find. It catches just over half of the last
occurrences and earns the rest of its accuracy by predicting "not last" on the
easy negatives. The matched bidirectional model raises that recall by more than half for
7% more parameters, because it reads the right-hand side. The wide model is
perfect offline.

## The streaming column is the leak

"Streaming" here does not retrain anything. It re-runs the *same weights* with
the backward scan truncated at the current position: at time `t` it can only
read `x_t, x_{t-1}, ..., x_0`. That is precisely what a deployed service would
have available when the label is needed now.

Offline 0.956 → streaming 0.682. Recall 0.891 → 0.378. The wide model falls from
1.000 to 0.656, which is the majority-class rate plus noise. The accuracy was
never about the model; it was borrowed from tokens that had not happened yet.

The per-position curve (`results/bidirectional_leakage.png`) adds a second,
subtler lesson. Streaming accuracy is *worst at the end* of the window (0.543 in
the last third, against 0.834 in the first). A truncated backward scan over a
long prefix is out of distribution for a network trained on short suffixes, so
the failure is not a gentle degradation — it is a different operating regime.
This is why "just deploy it, it will probably be fine" is a bad plan.

## A blunter leak: next-token prediction with the answer in the input

Point the same bidirectional encoder at the character windows and ask it for the
next token at every position. Position `t`'s backward state has already read
`x_{t+1}`, which is the target. Training converges to **0.153 bits per
character** on the test split, against 2.90–3.00 bpc for the honest causal
models and 3.40 bpc for a 4-gram.

Nothing about the architecture is wrong. The readout is wrong: a token-level
prediction head must not read a state that has seen the token it predicts.
Transformers solve this with a causal mask; a hand-rolled BiRNN has no such
built-in protection, so the mistake is one `concatenate` away. If the number
looks too good, check which direction was read.

## When bidirectional context is valid

* Offline labelling: POS tags, NER, punctuation restoration on recorded text,
  document classification, reranking complete candidate lists.
* Encoder side of an encoder-decoder (translation, summarisation) as long as
  the decoder is causal and the encoder never sees decoder targets.
* Chunked offline processing in batches, where a chunk-level latency budget is
  acceptable.

## When it is not

* **Streaming classification or tagging** where the decision for token `t` is
  consumed at time `t`: live captioning, live NER, real-time moderation, online
  anomaly detection, keystroke-level prediction.
* **Causal language modelling.** The next token must be produced before the
  future exists. A bidirectional LM is only meaningful as a masked/cloze model
  (BERT-style) or as two separate LMs (forward and backward) that are never
  asked to predict a token either of them has read.
* **Interactive generation** where a user waits for the first token. Buffering a
  window of `T` before answering is not free; it is `T` tokens of added latency,
  and for a 24-token window at 20 tokens/s that is 1.2 seconds.
* **Anything with a rolling edit budget.** If past outputs may be revised once
  the future arrives (as in some offline ASR systems), bidirectionality is
  acceptable — but say so, because the user-visible contract is different.

## A checklist before shipping a bidirectional model

1. Write down the timestamp at which each output is consumed, not just the
   timestamp of the input.
2. Ask whether token `t+1..T` will exist at that moment. If not, the backward
   direction is unavailable at inference, no matter how it was trained.
3. Evaluate in the deployment mode: truncated windows, streaming, realistic
   latency. An offline test score is not evidence for an online system.
4. If the model is a transformer encoder with any token-level head, verify the
   attention mask by inspection, then by an ablation: can the head still predict
   with the future masked? If accuracy collapses, the mask is wrong.
5. Keep a leakage test in the suite. A test that feeds a window whose future is
   replaced by `<pad>` and checks that the score degrades *gracefully*, rather
   than relying on the future, catches this class of bug before users do.

Distinguish three related-but-different problems: **leakage** (the model reads
the answer), **exposure bias** (teacher forcing at training, own samples at
inference), and **offline/online mismatch** (different input distributions at
serving time). They all make a metric lie, but they are fixed in different
places.
