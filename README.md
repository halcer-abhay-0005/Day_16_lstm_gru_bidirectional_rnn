# Day 16 — LSTM, GRU, bidirectional context, and a small language model

A character-level next-token model written from scratch in NumPy: LSTM and GRU
cells, hand-derived BPTT, three seeds each, and a bidirectional experiment that
measures what future context is worth and what it costs when the future is not
there. Plus part 2 of the FastAPI track (path and query parameters) serving the
trained model.

This follows Day 15's vanilla RNN. The point of doing it without a framework is
that Day 15's model died at sequence length 32; this one has gates, and I wanted
to see the gates in code and in measurements rather than call `nn.LSTM`.

## The short version

On 30,000 characters of *The Time Machine*, a 64-unit GRU reaches **2.92 bits
per character** on held-out text, a 64-unit LSTM **2.99**, and the best count
model (a 4-gram) **3.41**. A forward-only tagger cannot label a future-dependent
event; a bidirectional one with 7% more parameters raises positive recall from
0.58 to 0.89 on that event — and loses almost all of it when the future is
removed at inference time. A bidirectional encoder asked to predict the next
character while reading the whole window scores **0.15 bpc**, which is not
skill, it is the answer key.

## Results

### Next-token prediction

Corpus 29,975 characters, vocabulary 64 (62 characters, `<pad>`, `<unk>`),
window T=32. Train/val/test are contiguous blocks: 23,980 / 2,997 / 2,998
characters, 750 / 187 / 187 windows. Three seeds per architecture; the
checkpoint used for the figures and the API is the seed with the best
*validation* bpc.

| model | params | best epoch | val bpc | test bpc | test accuracy | train time |
|---|---|---|---|---|---|---|
| LSTM h=64 | 37,184 | 85 / 80 / 76 | 2.776 / 2.774 / 2.812 | 2.976 / 2.983 / 3.000 | 0.424 / 0.419 / 0.421 | 24–27 s |
| GRU h=64 | 28,928 | 37 / 39 / 34 | 2.736 / 2.762 / 2.728 | 2.932 / 2.913 / 2.904 | 0.439 / 0.431 / 0.432 | 10–11 s |

![Validation curves](results/lm_curves.png)

The GRU is smaller, converges in fewer epochs, and is slightly ahead on every
seed. The gap (0.07 bpc on test) is consistent but small; at matched parameters
the GRU would be wider, and that comparison was not run.

Count-model floor, same test split:

| model | test bpc | perplexity |
|---|---|---|
| 1-gram | 4.448 | 21.82 |
| 2-gram | 4.000 | 16.00 |
| 3-gram | 3.566 | 11.85 |
| 4-gram | 3.405 | 10.60 |

![Neural vs count models](results/lm_vs_baselines.png)

Both neural models clear the 4-gram by about 0.45 bpc. That is a real win and a
modest one; the trigram already captures most of the character-level structure
in 24k characters.

### What the gates do, measured

The LSTM's trained gates average `i=0.79`, `f=0.79`, `o=0.55`, with mean `|c|` of
3.74. Clamping a gate at evaluation time (weights untouched) gives the clearest
statement of purpose:

| variant | val bpc | val accuracy |
|---|---|---|
| as trained | **2.774** | 0.463 |
| forget = 1.0 | 4.836 | 0.242 |
| forget = 0.5 | 2.994 | 0.418 |
| forget = 0.0 | 3.506 | 0.322 |
| input = 0.0 | 5.691 | 0.161 |
| output = 1.0 | 7.559 | 0.082 |
| candidate = 0.0 | 5.691 | 0.161 |

![Gate ablations](results/gate_ablation.png)

Two sanity checks fall out of the table: input=0 and candidate=0 land on exactly
the same 5.691 bpc (in both cases `h=0` and the model can only use its output
bias), and forcing the forget gate fully open is *worse* than letting it settle
at 0.5. Selectivity, not maximal memory, is the point.

### Bidirectional context, and where it leaks

Synthetic labelling task: 24 symbols from an 8-symbol alphabet, label 1 when the
symbol never appears again later in the window. 31.9% positives, majority-class
accuracy 0.681.

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| forward LSTM | 11,042 | 0.798 | 0.578 | 0.798 | 0.578 |
| BiLSTM (matched) | 11,834 | **0.956** | **0.891** | 0.682 | 0.378 |
| BiLSTM (wide) | 22,082 | **1.000** | **0.999** | 0.656 | 0.354 |

"Streaming" keeps the trained weights and truncates the backward scan at the
current position. The matched model loses 0.27 accuracy and 0.51 recall without
being retrained. The wide model collapses to the majority-class rate.

![Accuracy by position](results/bidirectional_leakage.png)

The per-position curve is the part I did not expect: streaming accuracy is worst
at the *end* of the window (0.54 in the last third vs 0.83 in the first). A
backward scan over a long prefix is a different input regime from the short
suffixes it was trained on, so the failure is a regime change, not a graceful
degradation.

The blunt version: a bidirectional encoder that predicts the next character
while reading the whole window scores **0.153 bpc** on test, against 2.90–3.00
for the causal models. Nothing is wrong with the encoder; the readout is reading
its own target. Details in `docs/bidirectional.md` and
`results/leakage_demo.md`.

### Generation

Fixed-seed samples from three prompts, temperature {0.3, 0.7, 1.0}, top-k {all,
8}: all 24 are in `results/generation_samples.md`. None contains an 8-word run
copied from training. At temperature 0.3 the models fall into 21–43 character
loops (the GRU is the worst offender at 43); at 1.0 the distinct-2 ratio rises
from ~0.30 to ~0.56 and the text gets more varied and less coherent. Same
weights, different decoder.

A representative sample (GRU, temperature 0.7, top-k 8, seed 11):

```text
The Time Traveller beechide. He have tho ghes to the fires all the
Traveller a creat dow the
Time Trivellee this spence stove fure are said his plains ane this net roon a ment of it sod was a soore the Psychologist. The Medical Man, "
head
```

It has learned names, dialogue punctuation and sentence rhythm. It has not
learned English. That is what 24k characters and 29k parameters buy.

## Things that did not go as expected

* **The forget-bias 1.0 trick did not show up.** At 8 epochs a zero forget bias
  was better (3.583 vs 3.751 bpc), at 40 epochs still better (2.863 vs 2.938),
  and at 100 epochs the two tied within seed noise (2.774 vs 2.781). I left the
  bias at 1.0 for the main runs and wrote the experiment down
  (`results/forget_bias.csv`) instead of quietly keeping the folklore.
* **The forward tagger looked better than it was.** 0.798 accuracy against a
  0.681 majority rate reads like a working model; its recall on the class that
  matters was 0.578. Accuracy was the wrong summary.
* **A 0.07 bpc difference is not a verdict.** The GRU wins on all three seeds,
  but that is three samples from one corpus, at equal hidden width.
* **Test is consistently harder than validation** (0.15–0.21 bpc), because the
  test block is a later part of the book with different names and scenes. The
  gap is distribution shift, not overfitting.

## Quickstart

Requires Python 3.10+ (built on 3.15.2). NumPy, matplotlib, FastAPI, pytest;
no deep-learning framework.

```bash
make setup          # python3 -m venv .venv && pip install -r requirements.txt
make data           # download + clean the corpus (once; committed copy works offline)
make train          # 6 runs, ~2 min on CPU
make evaluate       # baselines, gate ablations, samples, figures
make align          # writes results/alignment_check.md
make tagger         # bidirectional study + leakage demo
make test           # 32 tests, incl. finite-difference gradient checks
make api            # http://127.0.0.1:8016/docs
make smoke          # records real requests + 422 bodies to results/api_smoke.log
```

`make all` runs data, training, evaluation, the bidirectional study, the
forget-bias experiment and the tests. Every run is seeded; the CSVs in
`results/` are the output of these commands, not hand-edited tables.

## API

`src/seq_gates/api.py`, served by `scripts/serve.py`. The served checkpoint is
the best validation bpc from `results/lm_runs.csv` (currently
`lm_gru_T32_h64_seed2`).

| endpoint | what it demonstrates |
|---|---|
| `GET /health` | liveness independent of the model artefact |
| `GET /model/info` | checkpoint, parameters, val/test bpc |
| `POST /generate` | JSON body with bounds (`temperature`, `n_tokens`, `top_k`) |
| `GET /samples?temperature=0.7&top_k=8&limit=2` | query params, defaults, optional `top_k` |
| `GET /vocab/{token_id}` | typed path param; 404 when the id is a valid integer but out of range |
| `GET /tickets/{ticket_id}` | the exercise endpoint; `/tickets/abc` is a 422 |
| `GET /tickets?priority=High&limit=10` | enum + bounded integer query params |

```bash
curl -s localhost:8016/tickets/abc | python3 -m json.tool
# {"detail":[{"type":"int_parsing","loc":["path","ticket_id"],
#  "msg":"Input should be a valid integer, unable to parse string as an integer",
#  "input":"abc"}]}
```

The 422 is produced by FastAPI's validation layer before the handler runs; the
anatomy of the body, and where it comes from, is in
`docs/fastapi_path_query.md`. `results/api_smoke.log` has 14 real
request/response pairs, including three different validation failures.

## Layout

```
data/          corpus.txt (committed), corpus_meta.json
models/        one .npz + .json per run, vocab.json, tagger checkpoints
results/       metrics, curves, samples, ablation tables, figures, logs
docs/          study notes, viva answers, dimensions, limitations
scripts/       prepare_corpus, train_lm, evaluate_lm, train_tagger,
               forget_bias_experiment, serve, api_smoke
src/seq_gates/ data, nn, lstm, gru, train, metrics, baselines, sampling,
               tagger, api
tests/         data alignment, gradient checks, API contract
```

`src/seq_gates/lstm.py` and `gru.py` are the parts worth reading: forward pass,
cache, and BPTT, with the derivations in comments. `tests/test_models.py` checks
both against central differences.

## Design decisions

* **NumPy, no framework.** The learning goal is the cell, and the gradient
  checks are the point. Also: PyTorch has no wheels for this Python version on
  this machine.
* **Character-level.** Small vocabulary, no OOV, readable samples. It makes the
  window 32 characters rather than 32 words, which is a real limitation.
* **Contiguous splits, not shuffled characters.** Shuffling would put each
  window's continuation in the test set.
* **Early stopping with the best weights restored.** Otherwise the saved model
  is not the model the "best epoch" refers to.
* **Representative seed chosen on validation.** The test split is reported, not
  used to pick a checkpoint.
* **The bidirectional study uses a task that *requires* the future**, so the
  leakage is structural and not a matter of interpretation.
* **Clamped-gate evaluations never train.** They are measurements of the trained
  network, and the code says so.

## Limitations

Short version: one novella, one layer, no dropout, no parameter-matched GRU,
three seeds, overlapping evaluation windows, synthetic tagging task, emulated
streaming, in-memory API. Full list in `docs/limitations.md`; the numbers should
be read as measurements of this setup, not as claims about LSTMs in general.

## Study notes

* `docs/lstm_gates.md` — what each gate does, with the ablation table
* `docs/gru_vs_lstm.md` — structural comparison and the trade-offs
* `docs/bidirectional.md` — when the future is context and when it is a leak
* `docs/next_token_prediction.md` — windows, vocabulary, padding, teacher forcing, metrics
* `docs/fastapi_path_query.md` — path vs query, 422 anatomy, the check question
* `docs/dimensions.md` — every tensor shape and parameter count, by hand
* `docs/model_card.md` — architecture, data, metrics, intended and unintended use
* `docs/viva_answers.md` — the four viva questions, answered without notes
* `docs/limitations.md` — what this work cannot support
