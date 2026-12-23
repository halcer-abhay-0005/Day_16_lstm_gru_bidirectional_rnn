"""Hit a running API and record exactly what came back.

    python scripts/serve.py --port 8016 &
    python scripts/api_smoke.py --base http://127.0.0.1:8016

The log is meant to be read by a human: request, status, and the body with the
422 validation detail unedited.  ``results/api_smoke.log`` in this repository is
the output of one such run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("health", "GET", "/health", None, None),
    ("model info", "GET", "/model/info", None, None),
    ("ticket by path id", "GET", "/tickets/3", None, None),
    ("ticket: string id in an int path", "GET", "/tickets/abc", None, None),
    ("ticket: unknown id", "GET", "/tickets/9999", None, None),
    ("tickets filtered by query", "GET", "/tickets", {"priority": "High", "limit": 3}, None),
    ("tickets: enum is case-sensitive", "GET", "/tickets", {"priority": "high"}, None),
    ("tickets: limit below bound", "GET", "/tickets", {"limit": 0}, None),
    ("vocab path id", "GET", "/vocab/5", None, None),
    ("vocab: bad path type", "GET", "/vocab/seven", None, None),
    ("vocab: id outside vocabulary", "GET", "/vocab/400", None, None),
    ("generate", "POST", "/generate", None, {"prompt": "The Time Traveller ", "n_tokens": 60, "temperature": 0.7, "seed": 5}),
    ("generate: temperature out of bounds", "POST", "/generate", None, {"prompt": "The ", "temperature": 3.0}),
    ("samples with query defaults overridden", "GET", "/samples", {"limit": 2, "top_k": 8, "temperature": 0.7, "n_tokens": 60}, None),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8016")
    ap.add_argument("--out", default=str(ROOT / "results" / "api_smoke.log"))
    args = ap.parse_args()

    lines: list[str] = [f"API smoke test against {args.base}", ""]
    with httpx.Client(base_url=args.base, timeout=30.0) as client:
        for name, method, path, params, payload in CASES:
            response = client.request(method, path, params=params, json=payload)
            lines.append(f"### {name}")
            lines.append(f"{method} {path}" + (f"  params={json.dumps(params)}" if params else ""))
            if payload:
                lines.append(f"body: {json.dumps(payload)}")
            lines.append(f"-> {response.status_code} {response.reason_phrase}")
            try:
                lines.append(json.dumps(response.json(), indent=2, ensure_ascii=False))
            except ValueError:
                lines.append(response.text)
            lines.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(CASES)} requests)")


if __name__ == "__main__":
    main()
