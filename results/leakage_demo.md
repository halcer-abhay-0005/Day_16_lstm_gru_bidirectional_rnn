# Bidirectional context and future leakage

Task: 24 symbols from an 8-symbol alphabet; label 1 means the symbol does not occur again later in the window. 31.9% of positions are positive; always predicting the majority class scores 0.681.

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| forward | 11042 | 0.798 | 0.578 | 0.798 | 0.578 |
| bidirectional-matched | 11834 | 0.956 | 0.891 | 0.682 | 0.378 |
| bidirectional-wide | 22082 | 1.000 | 0.999 | 0.656 | 0.354 |

Reading it:

* The forward model's accuracy looks respectable next to the majority rate, but its recall on the actual positives is 0.578: it mostly predicts "not last" and collects the easy negatives. It can see what has already happened, which says nothing about whether the symbol returns.
* The bidirectional model with *fewer* parameters reaches 0.956 offline. The information it needs is on the right, and it is allowed to look.
* Cut off that right context at inference (streaming column, 0.682) and the same weights fall back to roughly the forward model's level. Nothing was retrained; the future was simply removed.
* The wide BiLSTM reaches 1.000 offline and 0.656 streaming -- at the majority-class level. Its accuracy was almost entirely borrowed from the right-hand context.
* The per-position curve shows where streaming breaks: accuracy in the first third is 0.83, but 0.54 in the last third. A truncated backward scan over a long prefix is out of distribution for weights trained on short suffixes, so the degradation is not graceful.

## The blunter leak: next-token prediction with the answer in the input

The same bidirectional encoder was pointed at character windows and asked for the next token at every position. It scores **0.153 bits per character** on the test split, against 2.90-3.00 for the honest causal models and 3.41 for a 4-gram. That is not a modelling victory: position t+1's token is an input to the encoder when it predicts position t+1. A bidirectional LM must use masked attention or per-position masking, and its offline perplexity is not comparable to a causal model's.

![Accuracy by position](bidirectional_leakage.png)
