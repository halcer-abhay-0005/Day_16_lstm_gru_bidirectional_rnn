"""Does the forget-bias 1.0 initialisation actually help?

The claim is easy to repeat and rarely measured at this scale, so: two LSTM
initialisations, same seeds, eight epochs, identical data.  Only the bias of the
forget gate differs (1.0 vs 0.0; the sigmoid of the bias is 0.73 vs 0.50).

    python scripts/forget_bias_experiment.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seq_gates import data  # noqa: E402
from seq_gates.lstm import LSTM  # noqa: E402
from seq_gates.train import TrainConfig, evaluate_lm, train_lm  # noqa: E402

EPOCH_BUDGETS = [8, 40, 100]
SEEDS = [0, 1]


def main() -> int:
    text = (ROOT / "data" / "corpus.txt").read_text()
    vocab = data.Vocab.from_text(text)
    ids = vocab.encode(text)
    splits = data.split_ids(ids)
    train_w = data.build_windows(splits["train"], block=32, stride=32)
    val_w = data.build_windows(splits["val"], block=32, stride=16)

    rows = []
    for epochs in EPOCH_BUDGETS:
        print(f"== {epochs} epochs ==")
        for bias in (1.0, 0.0):
            finals = []
            for seed in SEEDS:
                model = LSTM(vocab.size, hidden=64, seed=seed, forget_bias=bias)
                cfg = TrainConfig(epochs=epochs, seed=seed)
                hist = train_lm(model, train_w, val_w, cfg, verbose=False)
                val = evaluate_lm(model, val_w)
                finals.append(val["bpc"])
                rows.append(
                    {
                        "forget_bias": bias,
                        "sigmoid_of_bias": round(1 / (1 + np.exp(-bias)), 3),
                        "epochs": epochs,
                        "seed": seed,
                        "val_bpc": round(val["bpc"], 4),
                        "train_loss": round(hist.train_loss[-1], 4),
                    }
                )
                print(f"  bias {bias} seed {seed}: val {val['bpc']:.3f} bpc")
            print(f"  bias {bias} mean over {len(SEEDS)} seeds: {np.mean(finals):.3f} bpc")

    out = ROOT / "results" / "forget_bias.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
