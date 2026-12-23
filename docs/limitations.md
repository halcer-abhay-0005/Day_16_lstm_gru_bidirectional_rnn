# Limitations

Written down while the results are fresh. Most of these bound what can be
claimed, not what was built.

## Data

* **One 1895 novella, 30,000 characters, one author.** That is roughly five
  pages of training text. Names, punctuation and sentence rhythm are Wells's.
  Anything said about LM quality applies to this corpus and nowhere else.
* **Character-level only.** No word or BPE run, so the vocabulary discussion is
  theoretical here. `<unk>` exists but the corpus is closed, so it is never
  exercised outside the API.
* **Contiguous splits, but overlapping evaluation windows.** Val and test
  windows use stride 16 on a 32-token window, so half of each window is shared
  with its neighbour. The bpc estimates are therefore correlated and slightly
  optimistic; the number of *independent* test tokens is about 1,500, not 3,000.
* **Test text is distributionally different** from validation text (later
  chapters, different characters). That shows up as a consistent 0.18–0.20 bpc
  gap between val and test that is not overfitting in the usual sense.

## Models

* **Single layer, no dropout, no weight tying, no learning-rate schedule, no
  layer norm.** Each of those would change the comparison, especially at this
  data size where the GRU overfits after epoch ~40.
* **Early stopping on validation, weights restored.** Good practice, but it
  means the reported "best epoch" is selected on the same split used for the
  reported val bpc — that number is optimistic by construction. Test bpc is the
  less biased figure.
* **Representative seeds were chosen by validation bpc**, never test. Even so,
  with three seeds, the reported test numbers are samples, not estimates with a
  confidence interval.
* **The GRU wins at equal hidden width, not equal parameters.** The
  parameter-matched GRU (width ≈ 74) was not run. The comparison is honest about
  this but narrower than the headline.
* **Gate ablations clamp gates post hoc.** They show the trained network's
  dependence on a gate; they are not the same as training without it.
* **The forget-bias experiment has two seeds** and stops at 100 epochs. It shows
  the usual claim does not hold here; it does not prove it is false in general.

## Bidirectional work

* **Synthetic labelling task.** Eight symbols, 24 positions, binary label,
  uniform symbol distribution. Real text has skewed frequencies and longer
  dependencies; the absolute accuracies will not transfer.
* **Streaming is emulated, not deployed.** The truncated backward scan uses
  weights trained with full future context, which is exactly the failure being
  demonstrated. A production fix would retrain causally or restructure the
  model, and that is not measured here.
* **The leaky next-token model is a deliberate strawman.** It shows what happens
  when a token-level head reads a state that has seen its target. It is not a
  claim about how real bidirectional LMs (masked or split-direction) behave.
* **One leakage test is not a guarantee.** The task was designed to require
  future information. A model can leak in ways a synthetic probe cannot detect.

## Generation

* **220-character samples from three prompts**, temperature grid {0.3, 0.7, 1.0}
  and top-k {none, 8}, one seed. No beam search, no repetition penalty, no
  nucleus sampling.
* **Samples are selected by grid position, not by eye** — every one of the 24
  appears in `results/generation_samples.md` — but the prompt choice is still
  mine, and prompts influence the result.
* **Copy-rate is an 8-word exact-match check.** It cannot detect near-copies,
  paraphrase-level memorisation, or memorisation of shorter fragments.

## Service

* **In-memory tickets**, reset on restart; no database, no auth, no rate
  limiting, one process, no persistence of generated text.
* **Model loaded per process**, cached after first use; no batching, so
  throughput under load is untested.
* **The API is a teaching artefact.** It has no model card endpoint, no input
  length cap on total generation cost beyond `n_tokens ≤ 400`, and no
  authentication.

## Measurements

* CPU-only NumPy on one machine (macOS, arm64, Python 3.15). Timings mean
  relative cost here, not absolute performance anywhere else.
* No statistical tests. Where differences are small (GRU vs LSTM at 0.07 bpc),
  the per-seed values are printed so a reader can decide how much to believe
  them.
