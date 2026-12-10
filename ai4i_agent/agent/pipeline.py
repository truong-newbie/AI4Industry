"""Single stable public seam: AnswerEngine.answer(raw_question) -> AnswerResult."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from agent.aggregator import AnytimeAggregator
from agent.parser import parse_question
from agent.reasoner import VLLMReasoner
from agent.retrieval import HybridRetriever
from agent.schemas import AnswerResult, QuestionType, load_config


class AnswerEngine:
    """Unified offline RAG + <=7.00B LLM question-answering engine."""

    def __init__(self, config_path: str | Path | None = None, load_neural: bool = True) -> None:
        self.cfg: dict[str, Any] = load_config(config_path)
        self.retriever = HybridRetriever(config_path=config_path, load_neural=load_neural)
        self.reasoner = VLLMReasoner(self.cfg)
        self.aggregator = AnytimeAggregator(self.reasoner, self.cfg)

    def warmup(self) -> None:
        """Warm up retrieval indexes and local tokenizers before live match starts."""
        pq = parse_question("Chuẩn mạng nào dùng cáp xoắn cặp?\na) 10BASE-T\nb) 10BASE2")
        self.retriever.retrieve(pq)

    async def answer_async(
        self, raw_question: str, question_type: QuestionType | str | None = None
    ) -> AnswerResult:
        t0 = time.monotonic()
        max_chars = int(self.cfg["reasoning"].get("max_question_chars", 4000))
        safe_raw = raw_question[:max_chars]

        pq = parse_question(safe_raw, question_type=question_type)
        retrieval = self.retriever.retrieve(pq)
        result = await self.aggregator.solve_with_watchdog(pq, retrieval, start_monotonic=t0)
        return result.model_copy(update={"latency_s": round(time.monotonic() - t0, 3)})

    def answer(self, raw_question: str, question_type: QuestionType | str | None = None) -> AnswerResult:
        """Synchronous entry point used by CLI, FastAPI, UI, and evaluation runners."""
        return asyncio.run(self.answer_async(raw_question, question_type=question_type))
