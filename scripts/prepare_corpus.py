"""Build the character corpus used by every experiment.

Run once::

    python scripts/prepare_corpus.py

The default source is *The Time Machine* (H. G. Wells, 1895) from Project
Gutenberg, which is public domain in the United States.  The script keeps a
30,000-character slice starting at Chapter I, normalises curly quotes and
dashes, and writes ``data/corpus.txt``.  After that file exists the download is
never repeated, so the experiment runs offline and reproduces the same numbers.

Why 30k characters: large enough that a 64-unit LSTM has something to chew on,
small enough that a NumPy training loop finishes in minutes and that a four-
hour exercise stays a four-hour exercise.  It also keeps a trigram baseline
competitive, which is useful honesty rather than a flaw.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://www.gutenberg.org/cache/epub/35/pg35.txt"
CITATION = (
    "Wells, H. G. The Time Machine (1895). Project Gutenberg eBook #35, "
    "public domain in the United States."
)


def fetch(url: str) -> str:
    """Download with urllib, falling back to curl.

    On machines behind a TLS-inspecting proxy, Python's bundled CA store
    rejects the connection while the system `curl` (which uses the keychain)
    succeeds.  Since this step is run once by a human, the fallback is worth
    more than a certificate lecture.
    """
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https source
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        print(f"urllib failed ({exc}); retrying with curl")
        import subprocess

        out = subprocess.run(
            ["curl", "-sSfL", "--max-time", "60", url],
            check=True,
            capture_output=True,
        )
        return out.stdout.decode("utf-8", errors="replace")


def strip_boilerplate(raw: str) -> str:
    start = raw.find("*** START OF")
    end = raw.find("*** END OF")
    if start == -1:
        raise ValueError("no Project Gutenberg start marker in source")
    body = raw[start:end if end != -1 else len(raw)]
    return body.split("\n", 1)[1] if "\n" in body else body


def clean(text: str) -> str:
    """Normalise typography, collapse whitespace, drop non-ASCII."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for bad, good in [("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'"),
                      ("\u2014", " - "), ("\u2013", "-"), ("\u00e9", "e"), ("_", "")]:
        text = text.replace(bad, good)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "".join(ch for ch in text if ch == "\n" or 32 <= ord(ch) < 127)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n +", "\n", text)
    return text.strip()


def chapter_one(body: str) -> str:
    """Skip title page and table of contents."""
    match = re.search(r"\n\s+I\.\s*\n", body)
    if not match:
        raise ValueError("could not find chapter I marker")
    return body[match.end() :]


def take_prefix(text: str, target: int) -> str:
    """Cut at a sentence boundary at or before ``target`` characters."""
    if len(text) <= target:
        return text
    window = text[:target]
    cut = max(window.rfind(". "), window.rfind(".\n"), window.rfind("? "), window.rfind("! "))
    if cut < target // 2:  # no sentence break nearby; fall back to a word break
        cut = window.rfind(" ")
    return window[: cut + 1].strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--chars", type=int, default=30_000)
    ap.add_argument("--force", action="store_true", help="re-download and rebuild")
    ap.add_argument("--out", default=str(ROOT / "data" / "corpus.txt"))
    args = ap.parse_args()

    out = Path(args.out)
    meta_path = out.with_name("corpus_meta.json")
    if out.exists() and not args.force:
        text = out.read_text()
        print(f"{out} exists ({len(text)} chars) -- nothing to do (use --force to rebuild)")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.url}")
    raw = fetch(args.url)
    text = take_prefix(clean(chapter_one(strip_boilerplate(raw))), args.chars)
    if len(text) < args.chars * 0.5:
        print("warning: extracted text is much shorter than requested", file=sys.stderr)
    out.write_text(text + "\n")
    meta = {
        "source": args.url,
        "citation": CITATION,
        "characters": len(text),
        "target_characters": args.chars,
        "unique_characters": len(set(text)),
        "extraction": "Gutenberg body -> Chapter I -> typography normalised -> sentence-boundary cut",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({len(text)} chars, {len(set(text))} unique)")
    print(f"wrote {meta_path}")
    print("first 160 chars:", repr(text[:160]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
