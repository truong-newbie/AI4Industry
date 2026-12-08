"""Anytime Aggregator: calc-aware fallback, guarded early return, selective n=3 voting, and 68s watchdog."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from typing import Any

import httpx

from agent.reasoner import VLLMReasoner
from agent.schemas import AnswerResult, ParsedQuestion, RetrievalResult

logger = logging.getLogger(__name__)

_LITERAL_GUARD_RE = re.compile(r"\b(?:sai|trừ|cả|tất cả)\b", re.IGNORECASE)


def _evidence_matches_context(evidence: str, context_text: str) -> bool:
    ev = re.sub(r"\s+", " ", evidence.strip().lower())
    if len(ev) < 12:
        return False
    ctx = re.sub(r"\s+", " ", context_text.lower())
    return ev in ctx


def can_early_return(pq: ParsedQuestion, retrieval: RetrievalResult, fallback: AnswerResult) -> bool:
    """Guarded early return: blocked for typos, calc, multi/tf/negated, compound options, or guard keywords."""
    if pq.type != "single":
        return False
    if pq.is_calc or retrieval.has_book_typo_note or pq.has_negation_cue or pq.has_compound_option:
        return False
    if _LITERAL_GUARD_RE.search(pq.stem):
        return False
    if fallback.confidence != "high":
        return False
    return _evidence_matches_context(fallback.evidence, retrieval.context_text)


def aggregate_votes(candidates: list[AnswerResult], pq: ParsedQuestion) -> AnswerResult:
    """Majority vote (tuple-wise for single/tf/negated, option-wise for multi)."""
    if len(candidates) == 1:
        return candidates[0]

    if pq.type == "multi":
        counts: Counter[str] = Counter()
        for c in candidates:
            for opt in c.answer:
                counts[opt] += 1
        threshold = (len(candidates) // 2) + 1
        voted = [k for k in pq.options if counts[k] >= threshold]
        if not voted:
            voted = candidates[0].answer
    else:
        tuples = [tuple(c.answer) for c in candidates]
        best_tuple, _ = Counter(tuples).most_common(1)[0]
        voted = list(best_tuple)

    # Pick representative candidate matching the winning vote
    best_cand = next((c for c in candidates if c.answer == voted), candidates[0])
    return best_cand.model_copy(update={"answer": voted})


class AnytimeAggregator:
    """Coordinates fast fallback, selective voting, and end-to-end 68s deadline enforcement."""

    def __init__(self, reasoner: VLLMReasoner, cfg: dict[str, Any]) -> None:
        self.reasoner = reasoner
        self.rcfg = cfg["reasoning"]
        self.profile = cfg["active_profile"]

    async def solve_with_watchdog(
        self,
        pq: ParsedQuestion,
        retrieval: RetrievalResult,
        start_monotonic: float,
    ) -> AnswerResult:
        deadline = start_monotonic + float(self.rcfg.get("deadline_seconds", 68.0))
        min_vote_rem = float(self.rcfg.get("min_voting_remaining_seconds", 20.0))

        async with httpx.AsyncClient() as client:
            rem_fb = max(2.0, min(25.0, deadline - time.monotonic()))
            try:
                fb_list = await asyncio.wait_for(
                    self.reasoner.run_once(client, pq, retrieval, fast=True, n=1, timeout_s=rem_fb),
                    timeout=rem_fb,
                )
                fallback = fb_list[0]
            except Exception as exc:
                logger.warning("Fast fallback failed (%s: %s); returning degraded answer.", type(exc).__name__, exc)
                default_opt = [sorted(pq.options.keys())[0]] if pq.options else ["a"]
                return AnswerResult(
                    answer=default_opt,
                    question_type=pq.type,
                    is_calc=pq.is_calc,
                    reasoning=f"Degraded fallback due to {type(exc).__name__}: {exc}",
                    citations=retrieval.citations,
                    confidence="low",
                    used_fallback=True,
                    book_typo_notes=[c.typo_note for c in retrieval.citations if c.has_book_typo_note],
                )

            if can_early_return(pq, retrieval, fallback):
                return fallback

            remaining = deadline - time.monotonic()
            vote_n = int(self.profile.get("voting_n", 3))
            if vote_n <= 1 or remaining <= min_vote_rem:
                return fallback

            precomputed_calc = None
            if pq.is_calc and fallback.python_trace:
                calc_val_parsed = None
                if fallback.calc_value is not None:
                    try:
                        calc_val_parsed = float(fallback.calc_value) if "." in fallback.calc_value else int(fallback.calc_value)
                    except ValueError:
                        calc_val_parsed = fallback.calc_value
                precomputed_calc = (fallback.python_trace, calc_val_parsed, "", fallback.reasoning)

            try:
                voted_list = await asyncio.wait_for(
                    self.reasoner.run_once(
                        client,
                        pq,
                        retrieval,
                        fast=False,
                        n=vote_n,
                        timeout_s=max(1.0, remaining - 0.5),
                        precomputed_calc=precomputed_calc,
                    ),
                    timeout=max(1.0, remaining),
                )
                return aggregate_votes(voted_list, pq)
            except Exception as exc:
                # Exiting async with httpx.AsyncClient closes active streams so vLLM aborts server decoding
                logger.warning("Voting pass failed (%s: %s); returning fast fallback.", type(exc).__name__, exc)
                return fallback.model_copy(update={"used_fallback": True})
