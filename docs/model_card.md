# Model card

## Model

Two character-level autoregressive language models, one LSTM and one GRU,
implemented in NumPy and trained from scratch for this exercise.

| | LSTM | GRU |
|---|---|---|
| file | `models/lm_lstm_T32_h64_seed{0,1,2}.npz` | `models/lm_gru_T32_h64_seed{0,1,2}.npz` |
| architecture | 1 layer, hidden 64 | 1 layer, hidden 64 |
| context | 32 characters | 32 characters |
| parameters | 37,184 | 28,928 |
| vocabulary | 64 (`<pad>`, `<unk>`, 62 characters) | same |
| output | softmax over 64 characters at every position | same |
| served checkpoint | — | `lm_gru_T32_h64_seed2` (best validation bpc) |

Readout is linear from the hidden state; input is a gathered embedding table
(equivalent to a one-hot matmul). Initialisation: uniform ±0.08 input table,
per-gate orthogonal recurrent blocks, forget bias 1.0 (LSTM), Gaussian readout
scaled by `1/sqrt(H)`.

## Training

* Data: 30,000-character excerpt of *The Time Machine* (H. G. Wells, 1895),
  Project Gutenberg #35, public domain in the US. Cleaned: typography
  normalised, non-ASCII dropped, paragraph breaks kept. Committed at
  `data/corpus.txt`.
* Split: contiguous 80/10/10 characters (23,980 / 2,997 / 2,998).
* Windows: T=32, stride 32 for training (750 windows), stride 16 for
  validation/test (187 each, overlapping — estimates are correlated).
* Optimiser: Adam, lr 3e-3, batch 32, global gradient clip 1.0, up to 100
  epochs, early stopping with patience 12 and best-weight restore.
* Seeds: 0, 1, 2 for each architecture. No dropout, no weight decay, no LR
  schedule.

## Metrics

Test split, token-weighted, bits per character (lower is better):

| seed | LSTM | GRU |
|---|---|---|
| 0 | 2.976 | 2.932 |
| 1 | 2.983 | 2.913 |
| 2 | 3.000 | 2.904 |

Baselines on the same split: 4-gram 3.405, 3-gram 3.566, 2-gram 4.000, 1-gram
4.448. Perplexity is vocabulary-dependent and only meaningful against these
baselines.

## Intended use

Teaching, ablation experiments, and a small demo API. Suitable for generating
short, visibly imperfect 19th-century-English-flavoured character sequences.

## Not intended for

* factual text, code, or anything where being wrong is expensive;
* production generation of any kind;
* any claim about LSTM vs GRU in general — this is one corpus, one width, three
  seeds;
* languages or character sets outside the training text (all non-ASCII input
  becomes `<unk>`);
* streaming or bidirectional labelling — the served model is causal by
  construction.

## Known failure modes

* Repeats phrases under low-temperature sampling (39–43 character loops at
  temperature 0.3).
* Invents words that look plausible (`beechide`, `Trivellee`).
* Loses coherence beyond roughly a sentence; the window is 32 characters.
* Reproduces the training text's names and dialogue punctuation, but no 8-word
  verbatim run was detected in the evaluated samples.
* Punctuation spacing reflects the 1895 typesetting in the corpus.
* Overfits after ~40 epochs at hidden 64 (GRU validation loss rises).

## Artefacts

* weights + config: `models/lm_*_T32_h64_seed*.{npz,json}`
* vocabulary: `models/vocab.json`
* training curves and run table: `results/lm_curves.csv`, `results/lm_runs.csv`
* ablations and samples: `results/lm_summary.md`, `results/generation_samples.md`
* environment: `results/run_metadata.json`
