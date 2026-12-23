"""Print one window, character by character, so the alignment can be eyeballed.

Acceptance criterion: "input/target alignment is correct".  A test asserts it;
this produces the human-readable artefact next to it.

    python scripts/check_alignment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seq_gates import data  # noqa: E402


def render(char: str) -> str:
    return {" ": "␣", "\n": "⏎"}.get(char, char)


def main() -> int:
    text = (ROOT / "data" / "corpus.txt").read_text()
    vocab = data.Vocab.from_text(text)
    ids = vocab.encode(text)
    splits = data.split_ids(ids)
    w = data.build_windows(splits["train"], block=16, stride=16)

    lines = [
        "# Alignment check",
        "",
        "One training window of length 16, decoded. `␣` is a space, `⏎` a newline.",
        "`y[t]` must equal `x[t+1]`; the last position predicts the token after the window.",
        "",
        "| t | x (input) | y (target) | mask |",
        "|---|---|---|---|",
    ]
    row = 0
    for t in range(w.block):
        xc = vocab.itos[int(w.x[row, t])]
        yc = vocab.itos[int(w.y[row, t])] if w.y[row, t] >= 0 else "—"
        lines.append(f"| {t} | `{render(xc)}` | `{render(yc)}` | {int(w.mask[row, t])} |")

    lines += [
        "",
        "Decoded window:",
        "",
        "```text",
        vocab.decode(w.x[row], skip_special=False),
        "```",
        "",
        "Alignment identity holds for every position: "
        f"`{bool((w.y[row, :-1] == w.x[row, 1:]).all())}` (all interior targets equal the next input token).",
        "",
        "Ragged tail of the last training window (padding + mask):",
        "",
        "```text",
        "x    = " + " ".join(f"{int(v):>3}" for v in w.x[-1]),
        "y    = " + " ".join(f"{int(v):>3}" for v in w.y[-1]),
        "mask = " + " ".join(f"{int(v):>3}" for v in w.mask[-1]),
        "```",
        "",
        f"Total training windows: {len(w)}; masked positions: {int((w.mask == 0).sum())}.",
    ]
    out = ROOT / "results" / "alignment_check.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    print(f"... wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
