# Daily report — Day 16

- **Assignment:** Day 16 - LSTM_GRU_BIDIRECTIONAL_RNN
- **Date:** 2026-12-23
- **Repository URL:** https://github.com/halcer-abhay-0005/Day_16_lstm_gru_bidirectional_rnn.git
- **Latest commit hash:** `2cc467c`
- **Pull Request:** N/A — no pull request created

## Topics learned

LSTM cell state and the three sigmoid gates; GRU update/reset gates and what
"no cell state" actually changes; bidirectional recurrence as a labelling tool;
next-token windows, vocabulary, padding/masking, teacher forcing, and evaluation
in bits per character. FastAPI path vs query parameters, type-hint validation,
optional defaults, and the automatic 422.

## What I can explain without notes

* Why `dc_t/dc_{t-1} = f_t` gives the LSTM a shortcut a tanh RNN does not have,
  and why that shortcut is not the same as the output path.
* The GRU's parameterisation, including that the reset gate multiplies the
  recurrent projection and that `h_t = (1-z)n + z h_{t-1}` keeps the old state
  when `z` is near 1.
* Why a bidirectional model is invalid for anything consumed as the sequence
  arrives, and how to demonstrate it without retraining (truncate the backward
  scan).
* Where a 422 comes from: request validation before the handler, with `loc`,
  `type`, `msg`, `input` telling the client exactly what to fix.
* Why next-token loss is a diagnostic, not a measure of language quality.

## Implementation completed

* `src/seq_gates/lstm.py`, `gru.py` — forward pass, cache, hand-derived BPTT,
  gate clamping for evaluation, numeric gradient checks.
* `src/seq_gates/data.py` — deterministic character vocabulary, contiguous
  splits, aligned windows with `<pad>` and `IGNORE` masks, batch iterator.
* `src/seq_gates/nn.py`, `train.py` — stable sigmoid, masked cross-entropy,
  orthogonal init, Adam, global-norm clipping, early stopping with weight
  restore.
* `src/seq_gates/metrics.py`, `baselines.py`, `sampling.py`, `tagger.py` —
  bpc/perplexity, 1–4-gram interpolated baselines, temperature/top-k sampling,
  forward vs bidirectional taggers with a streaming mode and a deliberately
  leaky next-token variant.
* `src/seq_gates/api.py` — seven endpoints, including the ticket path/query
  exercise, with 422/404 behaviour tested field by field.
* Six scripts: corpus prep, LM training, evaluation, bidirectional study,
  forget-bias experiment, server + smoke client.
* 6 LM checkpoints (2 architectures × 3 seeds), 4 tagger checkpoints, 4 figures,
  12 CSV/markdown result files, one API smoke log.

## Tests and experiment results

`pytest`: **32 passed**. Includes finite-difference gradient checks for every
parameter block of both cells, window alignment tests, padding/mask invariants,
and API contract tests that assert `loc` and `type` in the 422 body.

Headline numbers (test split, 3 seeds):

| model | params | test bpc |
|---|---|---|
| 4-gram baseline | — | 3.405 |
| LSTM h=64 | 37,184 | 2.976 / 2.983 / 3.000 |
| GRU h=64 | 28,928 | 2.932 / 2.913 / 2.904 |

Gate ablation (LSTM, val): as trained 2.774 bpc; forget=0 → 3.506; forget=1 →
4.836; input=0 → 5.691; output=1 → 7.559.

Bidirectional labelling: forward 0.798 accuracy / 0.578 positive recall;
matched BiLSTM 0.956 / 0.891 offline, 0.682 / 0.378 streaming. Leaky next-token
encoder: 0.153 bpc versus ~2.95 for the causal models.

## One bug and its root cause

The GRU's `dWh_n` was wrong: I wrote `a.T @ da` where `a = h_{t-1} @ Wh_n`,
instead of `h_{t-1}.T @ da`. The numeric check caught it immediately at a single
entry (numeric `0.000489`, analytic `-0.002502`), which is the whole reason that
check exists — the training loss was falling normally.

Root cause: I confused the *pre-reset projection* with the state that produces
it. The outer product that forms a weight gradient always has the layer's input
on the left. For `Wh_n` the input is `h_{t-1}`; `a` is the intermediate that the
reset gate then scales. Once the shape check passed, nothing else complained,
because both matrices are `(H, H)` and the wrong gradient still points downhill
for a while.

A second, quieter bug: the LSTM cached `h_t` after the update instead of
`h_{t-1}`, which corrupted the recurrent gradient while leaving the forward pass
perfect. Found by reading the code against the equation before running anything,
then locked down by the same gradient test.

## One design decision and why

Early stopping on validation loss with the best weights restored, and the
representative seed chosen by validation bpc rather than test. The first keeps
the saved checkpoint consistent with the epoch the report quotes; the second
keeps the test split out of the tuning loop. Both cost something — validation
numbers become optimistic and the choice is still a choice — but the alternative
(test-set model selection) makes the headline number meaningless.

## Blocker and what I tried

`urllib` refused to download the corpus: `CERTIFICATE_VERIFY_FAILED: self-signed
certificate in certificate chain`. Python's bundled CA store does not trust the
local TLS-inspecting proxy, while system `curl` does. I checked the source was
reachable with curl, then added a documented curl fallback in
`prepare_corpus.py` rather than disabling certificate verification. The corpus
is committed, so the download is a one-time step and CI/offline reruns never
touch the network.

Smaller friction: `starlette.testclient` emits a deprecation warning about
`httpx` vs `httpx2`; tests pass and the warning is upstream, so it is recorded
here rather than pinned away.

## Tomorrow's plan

* Port the last-occurrence tagging task to a single-head attention encoder and
  rerun the same streaming/leakage test, to see whether the failure mode is
  specific to recurrent backward scans.
* Run the parameter-matched GRU (width ≈ 74) against the LSTM, since the current
  comparison is at equal hidden width.
* Add a `<pad>`-based leakage test to the suite: replace the future with pads
  and require graceful, not catastrophic, degradation.
