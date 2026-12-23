# Language model results

Generated 2026-12-23T09:52:01+00:00 on macOS-27.2.1-arm64-arm-64bit-Mach-O with Python 3.15.2, NumPy 2.5.4.

Corpus: 29,975 characters, vocabulary 64 (including `<pad>` and `<unk>`), window T=32. Train/val/test characters: 23,980 / 2,997 / 2,998.
Val and test windows overlap by half, so their estimates are optimistic and correlated; train windows do not overlap.

## Runs

| arch | seed | params | best epoch | val bpc | test bpc | test acc | seconds |
|---|---|---|---|---|---|---|---|
| lstm | 0 | 37184 | 85 | 2.776 | 2.976 | 0.424 | 26.6 |
| lstm | 1 | 37184 | 80 | 2.774 | 2.983 | 0.419 | 25.6 |
| lstm | 2 | 37184 | 76 | 2.812 | 3.000 | 0.421 | 24.3 |
| gru | 0 | 28928 | 37 | 2.736 | 2.932 | 0.439 | 10.9 |
| gru | 1 | 28928 | 39 | 2.762 | 2.913 | 0.431 | 10.9 |
| gru | 2 | 28928 | 34 | 2.728 | 2.904 | 0.432 | 9.9 |

## Baselines (test split)

| model | test bpc | perplexity |
|---|---|---|
| 1-gram | 4.448 | 21.82 |
| 2-gram | 4.000 | 16.00 |
| 3-gram | 3.566 | 11.85 |
| 4-gram | 3.405 | 10.60 |

## Gate ablations (LSTM, validation split)

| variant | val bpc | val acc | what it removes |
|---|---|---|---|
| as trained | 2.774 | 0.463 |  |
| forget gate = 1.0 | 4.836 | 0.242 | never forget: cell state is carried unchanged |
| forget gate = 0.5 | 2.994 | 0.418 | fixed geometric decay |
| forget gate = 0.0 | 3.506 | 0.322 | no memory of previous step at all |
| input gate = 0.0 | 5.691 | 0.161 | nothing new can enter the cell |
| output gate = 1.0 | 7.559 | 0.082 | cell state always fully exposed |
| candidate = 0.0 | 5.691 | 0.161 | nothing to write, so memory stays at zero |

## Gate statistics (test split, as trained)

| arch | quantity | value |
|---|---|---|
| lstm | input | 0.7895 |
| lstm | forget | 0.7900 |
| lstm | output | 0.5473 |
| lstm | candidate_abs | 0.8447 |
| lstm | cell_abs | 3.7413 |
| lstm | hidden_abs | 0.8456 |
| gru | update | 0.0691 |
| gru | reset | 0.4570 |
| gru | candidate_abs | 0.5537 |
| gru | hidden_abs | 0.5155 |

## Samples

All twelve samples per architecture, unchanged and in generation order. Every one of them was drawn from the same saved weights; nothing was selected by eye.

### LSTM

**LSTM · T=0.3 · top-k=all · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller his for the said the Time Traveller the Time Traveller the ding the thing his of whe light the look a surned. "I the Psychologist the moveller the beck a modes of the wast and the Time Traveller the that the Time Travell
```
distinct-2 0.370 · longest repeat 25 chars · copied 8-word runs 0.00

**LSTM · T=0.7 · top-k=all · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller clicel at is in the was explome, shat that it hast of
the Psycholl prase, and a. but he becure. The Psycholly he sadd that seem dith sust the Medical Man the exporonist he
distly pereatry the dotres the fire in a than wa
```
distinct-2 0.471 · longest repeat 11 chars · copied 8-word runs 0.00

**LSTM · T=0.7 · top-k=8 · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller clicel at is mather was doritar, when that move
furn and has
wand ane
than the Time Traveller to the move bet had of a decting ackundest.

"It
the Psychologist. Then it he
minger the frough rave the wand his of a than wa
```
distinct-2 0.452 · longest repeat 18 chars · copied 8-word runs 0.00

**LSTM · T=1.0 · top-k=all · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller and
craish- in time..
"I sentene that thared, a durod the Maclick any
tha forf aist. Do'k arout. We all the yee Medencla beling heve myought if. Then Time Traveller, at he
brouss of intopprencly thime? We sam or oul
"aug
```
distinct-2 0.538 · longest repeat 15 chars · copied 8-word runs 0.00

### GRU

**GRU · T=0.3 · top-k=all · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller the Time Traveller to the Time Traveller the Time Traveller a ment the Time Traveller the Time Traveller dimonsions of the lather the room the light of the Time Traveller a more, and so the land the lable the Time Travel
```
distinct-2 0.252 · longest repeat 39 chars · copied 8-word runs 0.00

**GRU · T=0.7 · top-k=all · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller beechide. He ints this mather lads, pereard the
Traveller a book a oull a hiss hever to be the liss begin three at be that she bect antor the Medical Man in the persmet in
instond it as the lang the peasing the Time
Trim
```
distinct-2 0.420 · longest repeat 10 chars · copied 8-word runs 0.00

**GRU · T=0.7 · top-k=8 · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller beechide. He have tho ghes to the fires all the
Traveller a creat dow the
Time Trivellee this spence stove fure are said his plains ane this net roon a ment of it sod was a soore the Psychologist. The Medical Man, "
head
```
distinct-2 0.508 · longest repeat 10 chars · copied 8-word runs 0.00

**GRU · T=1.0 · top-k=all · seed 11** — prompt `The Time Traveller `

```text
The Time Traveller acl at explesifurenever foore?"

We net a gitll by of
the Praslate to the
Very Youre as amens, his of the
Tive Time Time
Travelifit.

Whoarida tore we haid his fring, was Time," shis, verion.

Chlough about simeast Filuc
```
distinct-2 0.545 · longest repeat 8 chars · copied 8-word runs 0.00

