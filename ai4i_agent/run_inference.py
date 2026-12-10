"""Single-process Dual I/O runner: FastAPI (--mode api, includes UI) and batch CLI (--mode cli)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from agent.parser import normalize_question_type_label
from agent.pipeline import AnswerEngine
from agent.schemas import AnswerResult, serialize_question
from ui_app import router as ui_router

logger = logging.getLogger(__name__)


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    question_type: Literal["auto", "single", "single_negated", "multi", "tf"] = "auto"


def create_app(config_path: str | None = None, load_neural: bool = True) -> FastAPI:
    """Create single-process FastAPI app sharing one AnswerEngine across API and UI."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = AnswerEngine(config_path=config_path, load_neural=load_neural)
        engine.warmup()
        app.state.engine = engine
        yield

    app = FastAPI(title="AI4Industry 2026 Offline RAG Agent", lifespan=lifespan)
    app.include_router(ui_router)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        engine: AnswerEngine = request.app.state.engine
        status = "ok" if (not load_neural or engine.retriever.neural_ready) else "degraded"
        return {
            "status": status,
            "profile": engine.cfg["active_profile_name"],
            "chunks_loaded": len(engine.retriever.chunks),
            "neural_ready": engine.retriever.neural_ready,
            "neural_errors": engine.retriever.neural_errors,
        }

    @app.post("/answer", response_model=AnswerResult)
    async def answer_endpoint(payload: AnswerRequest, request: Request) -> AnswerResult:
        engine: AnswerEngine = request.app.state.engine
        max_chars = int(engine.cfg["reasoning"].get("max_question_chars", 4000))
        if len(payload.question) > max_chars:
            raise HTTPException(status_code=400, detail=f"Question exceeds {max_chars} chars limit.")
        try:
            return await engine.answer_async(payload.question, question_type=payload.question_type)
        except Exception:
            logger.exception("Inference failed internally for question (%d chars).", len(payload.question))
            # Redact internal stack traces on API responses
            raise HTTPException(status_code=500, detail="Inference failed internally; check container logs.")

    return app


def _load_batch_inputs(input_path: Path) -> list[tuple[str, str, str | None]]:
    if input_path.suffix.lower() == ".csv":
        rows: list[tuple[str, str, str | None]] = []
        with input_path.open("r", encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f), start=1):
                qid = str(row.get("id") or idx)
                opts_raw = (row.get("options") or "").strip()
                parsed_opts = json.loads(opts_raw) if opts_raw.startswith(("{", "[")) else {}
                raw = row.get("raw_question") or serialize_question(
                    row.get("question", ""),
                    parsed_opts,
                )
                qtype = normalize_question_type_label(row.get("question_type") or row.get("type"))
                rows.append((qid, raw, qtype))
        return rows

    items = [json.loads(l) for l in input_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out: list[tuple[str, str, str | None]] = []
    for idx, item in enumerate(items, start=1):
        qid = str(item.get("id") or idx)
        raw = item.get("raw_question") or serialize_question(item.get("question", ""), item.get("options", {}))
        qtype = normalize_question_type_label(item.get("question_type") or item.get("type"))
        out.append((qid, raw, qtype))
    return out


def run_cli_batch(
    input_path: str | Path,
    output_path: str | Path,
    config_path: str | None = None,
    load_neural: bool = True,
) -> int:
    engine = AnswerEngine(config_path=config_path, load_neural=load_neural)
    engine.warmup()
    rows = _load_batch_inputs(Path(input_path))
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_p.open("w", encoding="utf-8") as f:
        for qid, raw_q, qtype in rows:
            res = engine.answer(raw_q, question_type=qtype)
            record = {"id": qid, **res.model_dump()}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="AI4Industry 2026 Offline Inference Runner")
    parser.add_argument("--mode", choices=["api", "cli"], default="api")
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--input", default=None, help="Batch input (.jsonl or .csv) for --mode cli")
    parser.add_argument("--output", default=None, help="Batch output (.jsonl) for --mode cli")
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()

    if args.mode == "cli":
        if not args.input or not args.output:
            parser.error("--mode cli requires --input and --output")
        count = run_cli_batch(args.input, args.output, args.config, load_neural=not args.lexical_only)
        print(f"Processed {count} questions -> {args.output}")
        return

    import uvicorn

    app = create_app(config_path=args.config, load_neural=not args.lexical_only)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
