"""Run the API: python scripts/serve.py [--port 8016] [--reload]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402

from seq_gates.api import create_app  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the Day 16 language model.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8016)
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--model", default=None, help="checkpoint stem, default = best validation bpc")
    args = ap.parse_args()

    if args.reload:
        # uvicorn's reloader needs an import string, so hand it the factory.
        uvicorn.run(
            "seq_gates.api:app",
            host=args.host,
            port=args.port,
            reload=True,
            app_dir=str(ROOT / "src"),
        )
    else:
        uvicorn.run(create_app(model_stem=args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
