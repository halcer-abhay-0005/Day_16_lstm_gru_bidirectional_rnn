# Alignment check

One training window of length 16, decoded. `␣` is a space, `⏎` a newline.
`y[t]` must equal `x[t+1]`; the last position predicts the token after the window.

| t | x (input) | y (target) | mask |
|---|---|---|---|
| 0 | `I` | `n` | 1 |
| 1 | `n` | `t` | 1 |
| 2 | `t` | `r` | 1 |
| 3 | `r` | `o` | 1 |
| 4 | `o` | `d` | 1 |
| 5 | `d` | `u` | 1 |
| 6 | `u` | `c` | 1 |
| 7 | `c` | `t` | 1 |
| 8 | `t` | `i` | 1 |
| 9 | `i` | `o` | 1 |
| 10 | `o` | `n` | 1 |
| 11 | `n` | `⏎` | 1 |
| 12 | `⏎` | `⏎` | 1 |
| 13 | `⏎` | `T` | 1 |
| 14 | `T` | `h` | 1 |
| 15 | `h` | `e` | 1 |

Decoded window:

```text
Introduction

Th
```

Alignment identity holds for every position: `True` (all interior targets equal the next input token).

Ragged tail of the last training window (padding + mask):

```text
x    =   3  46  51  54  58  46  55  42  41  11   3   5   0   0   0   0
y    =  46  51  54  58  46  55  42  41  11   3   5 -100 -100 -100 -100 -100
mask =   1   1   1   1   1   1   1   1   1   1   1   0   0   0   0   0
```

Total training windows: 1499; masked positions: 5.
