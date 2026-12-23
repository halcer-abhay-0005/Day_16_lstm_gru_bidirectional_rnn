"""Train the character-level LSTM and GRU next-token models.

    python scripts/train_lm.py --epochs 15 --seeds 0 1 2

Writes one checkpoint per (architecture, seed) under ``models/``, the per-epoch
curves to ``results/lm_curves.csv`` and the final numbers to
``results/lm_runs.csv``.  Three seeds per architecture, because a single run of
a 25k-parameter model on 24k characters is a coin toss dressed as a result.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seq_gates import data  # noqa: E402
from seq_gates.train import (  # noqa: E402
    TrainConfig,
    build_model,
    evaluate_lm,
    history_to_rows,
    save_run,
    train_lm,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.txt"))
    ap.add_argument("--block", type=int, default=32, help="window length T")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=12, help="early-stop after N epochs without val gain (0 = off)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--archs", nargs="+", default=["lstm", "gru"])
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.models)
    model_dir.mkdir(parents=True, exist_ok=True)

    text = Path(args.corpus).read_text()
    vocab = data.Vocab.from_text(text)
    ids = vocab.encode(text)
    splits = data.split_ids(ids, (0.8, 0.1, 0.1))
    train_w = data.build_windows(splits["train"], block=args.block, stride=args.block)
    val_w = data.build_windows(splits["val"], block=args.block, stride=args.block // 2)
    test_w = data.build_windows(splits["test"], block=args.block, stride=args.block // 2)

    print(f"corpus {len(text)} chars | vocab {vocab.size} | T={args.block}")
    print(f"windows: train {len(train_w)}, val {len(val_w)}, test {len(test_w)}")
    data.save_vocab(vocab, model_dir / "vocab.json")

    curve_rows: list[dict] = []
    run_rows: list[dict] = []
    for arch in args.archs:
        for seed in args.seeds:
            print(f"\n[{arch} seed={seed}] hidden={args.hidden} epochs={args.epochs}")
            model = build_model(arch, vocab.size, args.hidden, seed)
            cfg = TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                clip_norm=args.clip,
                seed=seed,
                patience=args.patience,
            )
            t0 = time.perf_counter()
            hist = train_lm(model, train_w, val_w, cfg)
            curve_rows.extend(history_to_rows(hist, arch, seed))

            val = evaluate_lm(model, val_w)
            test = evaluate_lm(model, test_w)
            stem = model_dir / f"lm_{arch}_T{args.block}_h{args.hidden}_seed{seed}"
            meta = save_run(
                model,
                cfg,
                stem,
                extra={
                    "block": args.block,
                    "val": val,
                    "test": test,
                    "seconds": hist.seconds,
                    "clip_events": len(hist.clip_events),
                    "best_epoch": hist.best_epoch,
                    "stopped_early": hist.stopped_early,
                    "vocab_file": "vocab.json",
                },
            )
            run_rows.append(
                {
                    "arch": arch,
                    "seed": seed,
                    "params": meta["params"],
                    "hidden": args.hidden,
                    "block": args.block,
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "val_bpc": val["bpc"],
                    "val_acc": val["acc"],
                    "test_bpc": test["bpc"],
                    "test_acc": test["acc"],
                    "test_ppl": test["ppl"],
                    "seconds": hist.seconds,
                    "clip_events": len(hist.clip_events),
                    "best_epoch": hist.best_epoch,
                    "stopped_early": hist.stopped_early,
                }
            )
            print(
                f"  -> test {test['bpc']:.3f} bpc | val {val['bpc']:.3f} bpc | "
                f"{hist.seconds:.1f}s | best epoch {hist.best_epoch} | {meta['params']} params"
            )

    with (out_dir / "lm_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)
    with (out_dir / "lm_runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)

    summary = {
        "corpus_chars": len(text),
        "vocab_size": vocab.size,
        "block": args.block,
        "train_windows": len(train_w),
        "val_windows": len(val_w),
        "test_windows": len(test_w),
        "train_tokens": int(splits["train"].size),
        "val_tokens": int(splits["val"].size),
        "test_tokens": int(splits["test"].size),
        "hidden": args.hidden,
        "epochs": args.epochs,
        "runs": run_rows,
    }
    (out_dir / "lm_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {out_dir / 'lm_curves.csv'}, {out_dir / 'lm_runs.csv'}, {out_dir / 'lm_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
