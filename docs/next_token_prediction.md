# Next-token prediction: windows, vocabulary, padding, teacher forcing, metrics

Study block, 60 minutes. Required output: explain the prediction target and the
metric.

## The target

Given a token sequence, the model learns `p(x_t | x_0 ... x_{t-1})` for every
position. One window of length `T` therefore yields `T` predictions, not one:

```
x = [T h e   T i m e   T r a v e l l e r]
y = [h e   T i m e   T r a v e l l e r ...]
```

`y[t] = x[t+1]` for every interior position, and the final position predicts the
token just past the window. The shift by exactly one is the entire task. Two
off-by-one conventions are common and both are wrong in the same way: predicting
`x[t]` (identity, trivially learnable) or predicting `x[t+2]` (skips a token,
and the model learns to copy position `t+1` instead of predicting). The
alignment is one function in this repo, `data.build_windows`, and it is tested
against hand-written expectations.

## Vocabulary

This experiment is character-level: 62 distinct characters plus `<pad>` and
`<unk>`, 64 entries, sorted for determinism. Character models have a small output
layer, never hit OOV, and make sample quality easy to read. Their weakness is
that a 32-character window is only a handful of words, so long-range syntax is
mostly invisible.

A word-level model needs a frequency cut-off, an `<unk>` bucket and handling for
rare names; a subword tokenizer (BPE) trades the two. All three change what
perplexity means, which is why the report also gives bits per character: bpc is
comparable across vocabularies, perplexity is not.

## Padding and masks

Windows are fixed length, so the last window of a split is short. It is padded
on the right with `<pad>`, and every padded position is masked out of the loss
(`IGNORE = -100`). Two invariants matter:

* pad tokens are never targets;
* the mask is a contiguous prefix, so a mask like `[1, 0, 1]` is a bug.

Writing the test for this found a real trap: the pad id is 0, and 0 is also a
legitimate token in a corpus. A test using `np.arange(10)` "proved" padding was
leaking because every real zero looked like a pad. The test was wrong, not the
code — real tokens must start at 1 for the check to mean anything. The same trap
exists in production when `<pad>` is added to a vocabulary whose ids are already
in use.

Padding is only needed because batches are rectangular. With one sequence per
batch there is nothing to pad; with bucketed lengths there is less padding but
more code. Here, fixed windows make padding a single ragged tail per split.

## Teacher forcing

Training feeds the model the *true* previous tokens and asks it to predict the
next one. One pass over a window produces all `T` losses in parallel, which is
why training a sequence model is fast even though generation is not.

At generation time the model only has its own previous outputs. That difference
is **exposure bias**. It is not leakage and it is not fixed by masking; it is
fixed (partly) by scheduled sampling, by training on model-generated prefixes, or
by accepting it and measuring what it costs.

The cost is visible in this repo's samples. Greedy/near-greedy decoding at
temperature 0.3 produces long verbatim loops (longest repeated substring of
39–43 characters) and a distinct-2 ratio around 0.30. At temperature 1.0 the
distinct-2 ratio rises to 0.55–0.57 and repeats shrink to 5–15 characters, at the
price of more outright nonsense. Both are the same weights; decoding is part of
the system.

## The metric

* **Cross-entropy** in nats per token: `-mean(log p(target))`.
* **Bits per character** = nats / ln 2. This is the number in the tables.
* **Perplexity** = `exp(mean nll)`. Interpretable as "effective number of equally
  likely choices", only comparable within the same vocabulary.
* **Token accuracy**: how often the argmax is the true next token. Easier to
  read than perplexity and much less sensitive to calibration.

All of these are computed with the mask, weighted by token count, on contiguous
held-out text. Nothing shuffles characters across the split, because a random
character split puts each window's own continuation into the test set.

Reported results (test split, 3 seeds, from `results/lm_summary.md`):

| model | test bpc |
|---|---|
| 1-gram | 4.448 |
| 2-gram | 4.000 |
| 3-gram | 3.566 |
| 4-gram | 3.405 |
| LSTM h=64 | 2.976 / 2.983 / 3.000 |
| GRU h=64 | 2.932 / 2.913 / 2.904 |

The neural models beat the best count model by about 0.45 bpc, which is a real
but modest win on 24k characters. Quoting only the neural number would hide how
much of the structure a trigram already captures.

## Why next-token accuracy is not language quality

A model can be excellent at the next token and still write badly:

* local fluency is cheap — `" the"` is often right regardless of meaning;
* the metric rewards the modal continuation, so safe, repetitive text scores
  well;
* a memorising model can quote training text and score beautifully
  (`copy_rate` is computed here to keep that honest);
* discourse-level properties — contradiction, drift, factual error — live far
  beyond a 32-character window and never appear in the loss;
* decoding choices (temperature, top-k) change perceived quality more than a
  0.1 bpc difference does.

So the evaluation here is deliberately plural: held-out bpc, count-model
baselines, three seeds, fixed-seed samples from a grid of temperatures, repetition
statistics, a copy-rate check against the training text, and a human sentence
about what the samples actually look like. None of them alone is a verdict.
