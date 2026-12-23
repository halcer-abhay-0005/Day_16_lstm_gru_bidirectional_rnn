"""Serving the character LM, plus the Day-16 FastAPI track (part 2 of 16).

Two things live here on purpose:

* the model endpoints (``/generate``, ``/samples``, ``/model/info``,
  ``/vocab/{token_id}``), which demonstrate path and query parameters with real
  validation;
* a tiny in-memory ticket resource (``/tickets/{ticket_id}``,
  ``/tickets?priority=High&limit=10``), which is the exercise the study plan
  asks for.  It is deliberately boring: the point is the typing rules, not the
  business logic.

Where the 422 comes from: FastAPI validates the request *before* the handler is
called.  A bad path segment, query value or JSON body raises
``RequestValidationError`` inside Starlette's routing layer, and FastAPI's
default exception handler serialises it as HTTP 422 with a ``detail`` list of
``{loc, msg, type}`` entries.  No handler code runs, so nothing can catch it
locally -- which is exactly what makes it trustworthy for clients.

The ticket store is in memory.  Restart the process and the tickets are back to
their seed values; that is a limitation, not an oversight.
"""

from __future__ import annotations

import csv
import os
from enum import Enum
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Path as PathParam, Query
from pydantic import BaseModel, Field

from . import data
from .nn import count_params
from .sampling import generate
from .train import load_run

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = ROOT / "models"
FALLBACK_STEM = "lm_gru_T32_h64_seed2"


class Priority(str, Enum):
    """Query-parameter values are validated against this enum.

    Case matters.  ``priority=high`` is a 422, not a silent no-match, because an
    enum member is not a string comparison that can quietly fail.
    """

    low = "Low"
    medium = "Medium"
    high = "High"
    critical = "Critical"


class Ticket(BaseModel):
    id: int
    title: str
    priority: Priority
    status: str
    owner: str


TICKETS: list[Ticket] = [
    Ticket(id=1, title="LSTM forget gate stuck at 1.0", priority=Priority.high, status="open", owner="ml-platform"),
    Ticket(id=2, title="Bidirectional tagger cannot be streamed", priority=Priority.critical, status="blocked", owner="ml-platform"),
    Ticket(id=3, title="Tokenizer drops curly quotes", priority=Priority.medium, status="open", owner="data"),
    Ticket(id=4, title="Add perplexity to the training log", priority=Priority.low, status="done", owner="ml-platform"),
    Ticket(id=5, title="Sampling repeats after 40 tokens", priority=Priority.medium, status="open", owner="research"),
    Ticket(id=6, title="Gradient clip fires on epoch 3", priority=Priority.high, status="investigating", owner="research"),
    Ticket(id=7, title="Document the 422 response shape", priority=Priority.low, status="done", owner="docs"),
    Ticket(id=8, title="Padding token leaks into targets", priority=Priority.critical, status="done", owner="data"),
    Ticket(id=9, title="BiLSTM accuracy collapses at inference", priority=Priority.high, status="open", owner="ml-platform"),
    Ticket(id=10, title="Model card has no limitations section", priority=Priority.medium, status="open", owner="docs"),
    Ticket(id=11, title="Three seeds disagree on the winner", priority=Priority.low, status="open", owner="research"),
    Ticket(id=12, title="Serve a model that is actually the best seed", priority=Priority.medium, status="open", owner="ml-platform"),
]


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=120, examples=["The Time Traveller "])
    n_tokens: int = Field(120, ge=1, le=400, description="Characters to sample after the prompt.")
    temperature: float = Field(0.8, gt=0.0, le=2.0, description="1.0 is the model's own distribution.")
    top_k: int | None = Field(None, ge=1, le=64, description="Keep only the k most likely next characters.")
    seed: int = Field(0, ge=0, le=2**31 - 1)


class GenerateResponse(BaseModel):
    prompt: str
    text: str
    n_tokens: int
    temperature: float
    top_k: int | None
    seed: int


class VocabEntry(BaseModel):
    token_id: int
    char: str
    is_special: bool


class ModelInfo(BaseModel):
    checkpoint: str
    arch: str
    hidden: int
    vocab_size: int
    params: int
    block: int
    val_bpc: float | None
    test_bpc: float | None


class Sample(BaseModel):
    temperature: float
    top_k: int | None
    seed: int
    text: str


def pick_best_checkpoint(models_dir: Path) -> str:
    """Lowest validation bpc in ``results/lm_runs.csv``, else a fixed fallback.

    Choosing on validation and not test is the whole point; the test split has
    already been looked at once during reporting and should not pick the
    checkpoint as well.
    """
    runs_csv = ROOT / "results" / "lm_runs.csv"
    if runs_csv.exists():
        with runs_csv.open() as f:
            rows = list(csv.DictReader(f))
        if rows:
            best = min(rows, key=lambda r: float(r["val_bpc"]))
            return f"lm_{best['arch']}_T{best['block']}_h{best['hidden']}_seed{best['seed']}"
    return FALLBACK_STEM


@lru_cache(maxsize=4)
def load_bundle(models_dir: str, stem: str):
    model, meta = load_run(Path(models_dir) / stem)
    vocab = data.load_vocab(Path(models_dir) / "vocab.json")
    return model, meta, vocab


class ModelBundle:
    """Lazily loaded checkpoint so /health works with no model on disk."""

    def __init__(self, models_dir: Path, stem: str) -> None:
        self.models_dir = models_dir
        self.stem = stem

    def get(self):
        try:
            return load_bundle(str(self.models_dir), self.stem)
        except FileNotFoundError as exc:  # pragma: no cover - depends on local files
            raise HTTPException(
                status_code=503,
                detail=f"checkpoint {self.stem!r} is not available; run scripts/train_lm.py first",
            ) from exc


def create_app(models_dir: str | Path | None = None, model_stem: str | None = None) -> FastAPI:
    directory = Path(models_dir or os.environ.get("SEQ_GATES_MODELS", DEFAULT_MODELS_DIR))
    stem = model_stem or os.environ.get("SEQ_GATES_MODEL") or pick_best_checkpoint(directory)
    bundle = ModelBundle(directory, stem)

    app = FastAPI(
        title="Day 16 gated language model",
        version="0.2.0",
        description=(
            "Character-level LSTM/GRU next-token model plus the Day-16 path/query "
            "parameter exercises. Bad types return the framework's 422 body; "
            "unknown ids return 404."
        ),
    )

    # -- diagnostics --------------------------------------------------------
    @app.get("/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/model/info", response_model=ModelInfo, tags=["model"])
    def model_info() -> ModelInfo:
        model, meta, vocab = bundle.get()
        return ModelInfo(
            checkpoint=bundle.stem,
            arch=meta["config"]["arch"],
            hidden=meta["config"]["hidden"],
            vocab_size=vocab.size,
            params=count_params(model.params()),
            block=int(meta.get("block", 32)),
            val_bpc=float(meta["val"]["bpc"]) if meta.get("val") else None,
            test_bpc=float(meta["test"]["bpc"]) if meta.get("test") else None,
        )

    # -- generation ---------------------------------------------------------
    @app.post("/generate", response_model=GenerateResponse, tags=["model"])
    def generate_text(req: GenerateRequest) -> GenerateResponse:
        model, _, vocab = bundle.get()
        text = generate(
            model,
            vocab,
            prompt=req.prompt,
            n_tokens=req.n_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
        )
        return GenerateResponse(
            prompt=req.prompt,
            text=text,
            n_tokens=req.n_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
        )

    @app.get("/samples", response_model=list[Sample], tags=["model"])
    def samples(
        temperature: float = Query(0.8, gt=0.0, le=2.0, description="Sampling temperature."),
        top_k: int | None = Query(None, ge=1, le=64, description="Optional top-k cut."),
        limit: int = Query(2, ge=1, le=10, description="How many samples to return."),
        n_tokens: int = Query(80, ge=1, le=400),
        seed: int = Query(7, ge=0, le=2**31 - 1),
    ) -> list[Sample]:
        """Query parameters with defaults, bounds and an optional value.

        ``temperature=3`` is rejected by FastAPI with a 422 before this function
        is entered; ``top_k`` omitted means "sample the full distribution".
        """
        model, _, vocab = bundle.get()
        out = []
        for i in range(limit):
            out.append(
                Sample(
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed + i,
                    text=generate(
                        model,
                        vocab,
                        prompt="The ",
                        n_tokens=n_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        seed=seed + i,
                    ),
                )
            )
        return out

    @app.get("/vocab/{token_id}", response_model=VocabEntry, tags=["model"])
    def vocab_entry(
        token_id: int = PathParam(..., ge=0, le=10_000, description="Integer index into the vocabulary."),
    ) -> VocabEntry:
        """Path parameter typed as ``int``.

        ``/vocab/seven`` never reaches this function: the path converter fails and
        FastAPI answers 422 with ``loc: ["path", "token_id"]``.  An id that is a
        valid integer but outside the vocabulary is a different failure -- the
        handler runs, and it raises 404 itself.
        """
        _, _, vocab = bundle.get()
        if token_id >= vocab.size:
            raise HTTPException(status_code=404, detail=f"token_id {token_id} is outside 0..{vocab.size - 1}")
        char = vocab.itos[token_id]
        return VocabEntry(token_id=token_id, char=char, is_special=char in data.SPECIALS)

    # -- the FastAPI-track ticket exercise ---------------------------------
    @app.get("/tickets", response_model=list[Ticket], tags=["tickets"])
    def list_tickets(
        priority: Priority | None = Query(None, description="Exact priority match; omitted returns all."),
        limit: int = Query(10, ge=1, le=100, description="Maximum number of tickets to return."),
    ) -> list[Ticket]:
        rows = [t for t in TICKETS if priority is None or t.priority == priority]
        return rows[:limit]

    @app.get("/tickets/{ticket_id}", response_model=Ticket, tags=["tickets"])
    def get_ticket(
        ticket_id: int = PathParam(..., ge=1, description="Numeric ticket id."),
    ) -> Ticket:
        for ticket in TICKETS:
            if ticket.id == ticket_id:
                return ticket
        raise HTTPException(status_code=404, detail=f"ticket {ticket_id} not found")

    return app


app = create_app()
