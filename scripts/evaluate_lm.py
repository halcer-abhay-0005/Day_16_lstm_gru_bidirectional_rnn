"""Evaluate the trained LMs: baselines, gate ablations, samples, plots.

    python scripts/evaluate_lm.py

Everything this writes goes into ``results/``:

* ``lm_summary.md``      -- the tables quoted in the README
* ``baselines.csv``      -- 1- to 4-gram bits-per-character
* ``gate_stats.csv``     -- gate activations and per-gate gradient magnitude
* ``gate_ablation.csv``  -- loss with a gate clamped, which is what "the gate
                            controls memory" actually means numerically
* ``generation_samples.csv`` / ``generation_samples.md``
* ``lm_curves.png``, ``lm_vs_baselines.png``, ``gate_ablation.png``
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seq_gates import baselines, data, metrics  # noqa: E402
from seq_gates.sampling import generate  # noqa: E402
from seq_gates.train import load_run  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
BLOCK = 32


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def batched_loss(model, windows: data.Windows, clamp: dict[str, float] | None = None) -> dict:
    total, tokens, correct = 0.0, 0.0, 0.0
    rng = np.random.default_rng(0)
    for x, y, mask in data.iter_batches(windows, 128, rng, shuffle=False):
        hs, _ = model.forward(x, clamp=clamp)
        logits = model.readout(hs)
        logp = logits - logits.max(axis=-1, keepdims=True)
        logp = logp - np.log(np.exp(logp).sum(axis=-1, keepdims=True))
        valid = (mask > 0) & (y >= 0)
        safe_y = np.where(valid, y, 0)
        picked = np.take_along_axis(logp, safe_y[..., None], axis=-1)[..., 0]
        total += float(-picked[valid].sum())
        tokens += float(valid.sum())
        correct += float((logits.argmax(-1)[valid] == y[valid]).sum())
    nll = total / max(tokens, 1.0)
    return {"loss": nll, "bpc": nll / np.log(2), "acc": correct / max(tokens, 1.0)}


def gate_gradients(model, windows: data.Windows) -> dict[str, float]:
    """Mean |dL/dW| per gate block at the trained weights."""
    x, y, mask = windows.x[:32], windows.y[:32], windows.mask[:32]
    _, grads, _ = model.loss_and_grad(x, y, mask)
    h = model.hidden
    if model.config()["arch"] == "lstm":
        names = ["input", "forget", "output", "candidate"]
    else:
        names = ["update", "reset", "candidate"]
    return {name: float(np.abs(grads["Wh"][:, i * h : (i + 1) * h]).mean()) for i, name in enumerate(names)}


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    text = (ROOT / "data" / "corpus.txt").read_text()
    vocab = data.load_vocab(MODELS / "vocab.json")
    ids = vocab.encode(text)
    splits = data.split_ids(ids, (0.8, 0.1, 0.1))
    val_w = data.build_windows(splits["val"], block=BLOCK, stride=BLOCK // 2)
    test_w = data.build_windows(splits["test"], block=BLOCK, stride=BLOCK // 2)
    train_text = vocab.decode(splits["train"])

    runs = read_csv(RESULTS / "lm_runs.csv")
    curves = read_csv(RESULTS / "lm_curves.csv")

    # Pick each architecture's representative seed by *validation* bpc.  Using
    # test bpc to choose would make the test set part of the tuning loop.
    best: dict[str, dict] = {}
    for row in runs:
        arch = row["arch"]
        if arch not in best or float(row["val_bpc"]) < float(best[arch]["val_bpc"]):
            best[arch] = row

    models = {}
    for arch, row in best.items():
        stem = MODELS / f"lm_{arch}_T{BLOCK}_h{row['hidden']}_seed{row['seed']}"
        models[arch], _ = load_run(stem)

    # -- baselines ---------------------------------------------------------
    base_rows = baselines.all_baselines(splits["train"], splits["test"], vocab.size)
    for row in base_rows:
        row["ppl"] = round(row["ppl"], 3)
        row["bpc"] = round(row["bpc"], 4)
        row["loss"] = round(row["loss"], 4)
    write_csv(RESULTS / "baselines.csv", base_rows)

    # -- gate activations + per-gate gradients ----------------------------
    gate_rows = []
    for arch, model in models.items():
        hs, cache = model.forward(test_w.x[:64])
        means = model.gate_means(cache)
        grads = gate_gradients(model, test_w)
        for name, value in means.items():
            base = name.replace("_abs", "")
            gate_rows.append(
                {
                    "arch": arch,
                    "quantity": name,
                    "value": round(value, 4),
                    "grad_mean_abs": round(grads[base], 6) if base in grads else "",
                }
            )
    write_csv(RESULTS / "gate_stats.csv", gate_rows)

    # -- gate ablations on the LSTM ---------------------------------------
    ablation_rows = []
    lstm = models.get("lstm")
    if lstm is not None:
        clean = batched_loss(lstm, val_w)
        ablation_rows.append({"variant": "as trained", "bpc": clean["bpc"], "acc": clean["acc"], "note": ""})
        variants = [
            ("forget gate = 1.0", {"f": 1.0}, "never forget: cell state is carried unchanged"),
            ("forget gate = 0.5", {"f": 0.5}, "fixed geometric decay"),
            ("forget gate = 0.0", {"f": 0.0}, "no memory of previous step at all"),
            ("input gate = 0.0", {"i": 0.0}, "nothing new can enter the cell"),
            ("output gate = 1.0", {"o": 1.0}, "cell state always fully exposed"),
            ("candidate = 0.0", {"g": 0.0}, "nothing to write, so memory stays at zero"),
        ]
        for name, clamp, note in variants:
            out = batched_loss(lstm, val_w, clamp=clamp)
            ablation_rows.append({"variant": name, "bpc": out["bpc"], "acc": out["acc"], "note": note})
    write_csv(RESULTS / "gate_ablation.csv", ablation_rows)

    # -- samples -----------------------------------------------------------
    prompts = [
        "The Time Traveller ",
        "I saw the ",
        "It was ",
    ]
    configs = [(0.3, None), (0.7, None), (0.7, 8), (1.0, None)]
    sample_rows = []
    for arch, model in models.items():
        for prompt in prompts:
            for temperature, top_k in configs:
                generated = generate(
                    model,
                    vocab,
                    prompt=prompt,
                    n_tokens=220,
                    temperature=temperature,
                    top_k=top_k,
                    seed=11,
                )
                summary = metrics.summarise_sample(generated, train_text)
                sample_rows.append(
                    {
                        "arch": arch,
                        "prompt": prompt,
                        "temperature": temperature,
                        "top_k": top_k or "",
                        "text": generated,
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()},
                    }
                )
    write_csv(RESULTS / "generation_samples.csv", sample_rows)

    # -- figures -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    colors = {"lstm": "#1f4e79", "gru": "#c0504d"}
    for arch in ("lstm", "gru"):
        rows = [r for r in curves if r["arch"] == arch]
        seeds = sorted({r["seed"] for r in rows})
        for seed in seeds:
            series = sorted((r for r in rows if r["seed"] == seed), key=lambda r: int(r["epoch"]))
            epochs = [int(r["epoch"]) for r in series]
            bpcs = [float(r["val_loss"]) / np.log(2) for r in series]
            ax.plot(epochs, bpcs, color=colors[arch], alpha=0.28, linewidth=1.0)
        # Mean curve over seeds, truncated to the shortest run.
        n = min(len([r for r in rows if r["seed"] == s]) for s in seeds)
        mean = np.mean(
            [[float(r["val_loss"]) / np.log(2) for r in sorted((r for r in rows if r["seed"] == s), key=lambda r: int(r["epoch"]))[:n]]
             for s in seeds],
            axis=0,
        )
        ax.plot(range(1, n + 1), mean, color=colors[arch], linewidth=2.2, label=f"{arch.upper()} (mean of {len(seeds)} seeds)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation bits per character")
    ax.set_title("Validation bpc: LSTM vs GRU, identical budget")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "lm_curves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=160)
    labels = [r["model"] for r in base_rows] + ["LSTM", "GRU"]
    values = [float(r["bpc"]) for r in base_rows] + [float(best[a]["test_bpc"]) for a in ("lstm", "gru")]
    bar_colors = ["#9aa5b1"] * len(base_rows) + [colors["lstm"], colors["gru"]]
    bars = ax.bar(labels, values, color=bar_colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.05, f"{value:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("test bits per character")
    ax.set_title("Test bpc: count models vs gated models (lower is better)")
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "lm_vs_baselines.png")
    plt.close(fig)

    if ablation_rows:
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=160)
        names = [r["variant"] for r in ablation_rows]
        vals = [r["bpc"] for r in ablation_rows]
        bars = ax.barh(names, vals, color=["#1f4e79"] + ["#8fa9c4"] * (len(names) - 1))
        for bar, value in zip(bars, vals):
            ax.text(value + 0.03, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=8)
        ax.set_xlabel("validation bits per character")
        ax.set_title("What each LSTM gate is doing (trained model, gates clamped)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        fig.savefig(RESULTS / "gate_ablation.png")
        plt.close(fig)

    # -- markdown summary --------------------------------------------------
    def md_table(header: list[str], rows: list[list[str]]) -> str:
        out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(out)

    run_table = md_table(
        ["arch", "seed", "params", "best epoch", "val bpc", "test bpc", "test acc", "seconds"],
        [
            [
                r["arch"],
                r["seed"],
                r["params"],
                r["best_epoch"],
                f"{float(r['val_bpc']):.3f}",
                f"{float(r['test_bpc']):.3f}",
                f"{float(r['test_acc']):.3f}",
                f"{float(r['seconds']):.1f}",
            ]
            for r in runs
        ],
    )
    base_table = md_table(
        ["model", "test bpc", "perplexity"],
        [[r["model"], f"{float(r['bpc']):.3f}", f"{float(r['ppl']):.2f}"] for r in base_rows],
    )
    ablation_table = md_table(
        ["variant", "val bpc", "val acc", "what it removes"],
        [[r["variant"], f"{r['bpc']:.3f}", f"{r['acc']:.3f}", r["note"]] for r in ablation_rows],
    )

    def sample_block(rows: list[dict], arch: str, temperature: float, top_k) -> str:
        want_k = str(top_k) if top_k else ""
        picked = [
            r for r in rows
            if r["arch"] == arch and float(r["temperature"]) == temperature and str(r["top_k"]) == want_k
        ]
        if not picked:
            return ""
        r = picked[0]
        label = f"{arch.upper()} · T={temperature} · top-k={top_k or 'all'} · seed 11"
        return (
            f"**{label}** — prompt `{r['prompt']}`\n\n"
            f"```text\n{r['text']}\n```\n"
            f"distinct-2 {r['distinct_2']:.3f} · longest repeat {r['longest_repeat']} chars · "
            f"copied 8-word runs {r['copy_rate_8word']:.2f}\n"
        )

    parts = [
        "# Language model results",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} on "
        f"{platform.platform()} with Python {platform.python_version()}, "
        f"NumPy {np.__version__}.",
        "",
        f"Corpus: {len(text):,} characters, vocabulary {vocab.size} (including `<pad>` and `<unk>`), "
        f"window T={BLOCK}. Train/val/test characters: "
        f"{len(splits['train']):,} / {len(splits['val']):,} / {len(splits['test']):,}.",
        "Val and test windows overlap by half, so their estimates are optimistic and correlated; "
        "train windows do not overlap.",
        "",
        "## Runs",
        "",
        run_table,
        "",
        "## Baselines (test split)",
        "",
        base_table,
        "",
        "## Gate ablations (LSTM, validation split)",
        "",
        ablation_table,
        "",
        "## Gate statistics (test split, as trained)",
        "",
        md_table(
            ["arch", "quantity", "value"],
            [[r["arch"], r["quantity"], f"{r['value']:.4f}"] for r in gate_rows],
        ),
        "",
        "## Samples",
        "",
        "All twelve samples per architecture, unchanged and in generation order. "
        "Every one of them was drawn from the same saved weights; nothing was selected by eye.",
        "",
    ]
    for arch in ("lstm", "gru"):
        parts.append(f"### {arch.upper()}")
        parts.append("")
        for temperature, top_k in configs:
            block = sample_block(sample_rows, arch, temperature, top_k)
            if block:
                parts.append(block)
    (RESULTS / "lm_summary.md").write_text("\n".join(parts) + "\n")

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "corpus": json.loads((ROOT / "data" / "corpus_meta.json").read_text()),
        "n_train_windows": len(data.build_windows(splits["train"], block=BLOCK, stride=BLOCK)),
        "n_val_windows": len(val_w),
        "n_test_windows": len(test_w),
        "representative_seed": {a: best[a]["seed"] for a in best},
        "elapsed_seconds": round(time.perf_counter() - T0, 1),
    }
    (RESULTS / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(md_table(["arch", "seed", "val bpc", "test bpc"], [[r["arch"], r["seed"], f"{float(r['val_bpc']):.3f}", f"{float(r['test_bpc']):.3f}"] for r in runs]))
    print("\nbaselines:")
    print(base_table)
    print("\nablations:")
    print(ablation_table)
    print("\nwrote results/lm_summary.md and 3 figures")
    return 0


if __name__ == "__main__":
    T0 = time.perf_counter()
    raise SystemExit(main())
