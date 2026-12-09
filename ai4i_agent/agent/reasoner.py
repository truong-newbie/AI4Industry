"""Async vLLM Reasoner: decoupled python_calc + output branches + SI/bitstring matcher."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

from agent.prompts import (
    CALC_CODE_JSON_SCHEMA,
    LOOKUP_JSON_SCHEMA,
    SYSTEM_PROMPT,
    build_calc_code_prompt,
    build_lookup_prompt,
    build_option_judgement_prompt,
    build_option_judgement_schema,
)
from agent.schemas import AnswerResult, ConfidenceLevel, ParsedQuestion, RetrievalResult
from agent.tools import python_calc

_UNIT_FACTORS: dict[str, tuple[str, float]] = {
    "ns": ("s", 1e-9),
    "µs": ("s", 1e-6),
    "us": ("s", 1e-6),
    "ms": ("s", 1e-3),
    "s": ("s", 1.0),
    "giây": ("s", 1.0),
    "bit/s": ("bps", 1.0),
    "bps": ("bps", 1.0),
    "kbit/s": ("bps", 1e3),
    "kbps": ("bps", 1e3),
    "mbit/s": ("bps", 1e6),
    "mbps": ("bps", 1e6),
    "hz": ("hz", 1.0),
    "khz": ("hz", 1e3),
    "mhz": ("hz", 1e6),
    "mm": ("m", 1e-3),
    "cm": ("m", 1e-2),
    "m": ("m", 1.0),
    "km": ("m", 1e3),
}

_NUM_UNIT_RE = re.compile(
    r"([+-]?\d+(?:[.,]\d+)?(?:\s*[eE][+-]?\d+)?)\s*(kbit/s|mbit/s|bit/s|kbps|mbps|mhz|khz|hz|µs|us|ms|ns|giây|km|cm|mm|m|s|%)?(?![a-zA-ZÀ-ỹ0-9_])",
    re.IGNORECASE,
)
_UNIT_TOKEN_RE = re.compile(
    r"(?<![a-zA-ZÀ-ỹ0-9_])(kbit/s|mbit/s|bit/s|kbps|mbps|mhz|khz|hz|µs|us|ms|ns|giây|km|cm|mm|m|s)(?![a-zA-ZÀ-ỹ0-9_])",
    re.IGNORECASE,
)


def _canonicalize_answers(raw_ans: list[str], valid_keys: set[str]) -> list[str]:
    if not valid_keys:
        # Open-ended question without a/b/c/d options: preserve short non-empty answer strings
        return [str(item).strip() for item in raw_ans if str(item).strip()][:3]
    cleaned: list[str] = []
    for item in raw_ans:
        tok = str(item).strip().lower().rstrip(".)")
        if tok in valid_keys and tok not in cleaned:
            cleaned.append(tok)
    if not cleaned:
        return [sorted(valid_keys)[0]]
    return cleaned


def _parse_json_response(content: str) -> dict[str, Any]:
    txt = content.strip()
    # Strip <think>...</think> if model emitted thinking tags before JSON
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        # Salvage partial JSON when truncated by max_tokens
        judgements_salvaged: dict[str, dict[str, Any]] = {}
        for m_j in re.finditer(
            r'"([a-fA-F])"\s*:\s*\{\s*"is_true"\s*:\s*(true|false)(?:\s*,\s*"evidence"\s*:\s*"([^"]*)")?',
            txt,
        ):
            judgements_salvaged[m_j.group(1).lower()] = {
                "is_true": m_j.group(2) == "true",
                "evidence": m_j.group(3) or "",
            }
        m_ans = re.search(r'"answer"\s*:\s*\[([^\]]+)\]', txt)
        ans_items = re.findall(r'"([^"]+)"', m_ans.group(1)) if m_ans else []
        if ans_items or judgements_salvaged:
            m_conf = re.search(r'"confidence"\s*:\s*"(high|medium|low)"', txt)
            m_cid = re.search(r'"chunk_id"\s*:\s*"([^"]*)"', txt)
            m_ev = re.search(r'"evidence"\s*:\s*"([^"]*)', txt)
            return {
                "answer": ans_items,
                "confidence": m_conf.group(1) if m_conf else "medium",
                "chunk_id": m_cid.group(1) if m_cid else "",
                "evidence": m_ev.group(1) if m_ev else "",
                "reasoning": "Salvaged from truncated JSON output.",
                "judgements": judgements_salvaged,
            }
        raise


def match_calc_to_option(
    calc_value: Any,
    options: dict[str, str],
    unit_hint: str = "",
    rel_tol: float = 0.02,
) -> list[str] | None:
    """Deterministically match python_calc output (bitstring or SI-scaled float) against options."""
    if calc_value is None or not options:
        return None

    # 1. Exact bitstring match preserving leading zeros
    if isinstance(calc_value, str) and re.fullmatch(r"[01]{2,}", calc_value.strip()):
        target_bits = calc_value.strip()
        bit_matches = [k for k, v in options.items() if re.search(rf"(?<![01]){re.escape(target_bits)}(?![01])", v)]
        if len(bit_matches) == 1:
            return bit_matches

    if not isinstance(calc_value, (int, float)):
        return None

    val = float(calc_value)
    hint_low = unit_hint.lower().strip()
    if hint_low in _UNIT_FACTORS:
        base_dim, hint_scale = _UNIT_FACTORS[hint_low]
    else:
        m_hint = _UNIT_TOKEN_RE.search(hint_low)
        base_dim, hint_scale = _UNIT_FACTORS.get(m_hint.group(1).lower(), ("", 1.0)) if m_hint else ("", 1.0)
    val_si = val * hint_scale

    matched: list[str] = []
    for key, opt_text in options.items():
        for num_s, unit_s in _NUM_UNIT_RE.findall(opt_text):
            if not num_s:
                continue
            try:
                opt_num = float(num_s.replace(",", ".").replace(" ", ""))
            except ValueError:
                continue
            opt_unit = (unit_s or "").lower()
            if opt_unit == "%":
                # Match either direct percentage (72%) or fraction (0.72)
                if math.isclose(opt_num, val, rel_tol=rel_tol, abs_tol=1e-6) or math.isclose(
                    opt_num / 100.0, val, rel_tol=rel_tol, abs_tol=1e-6
                ):
                    matched.append(key)
                    break
                continue
            opt_dim, opt_scale = _UNIT_FACTORS.get(opt_unit, ("", 1.0))
            if base_dim and opt_dim:
                if opt_dim != base_dim:
                    continue
                if math.isclose(opt_num * opt_scale, val_si, rel_tol=rel_tol, abs_tol=1e-12):
                    matched.append(key)
                    break
            elif base_dim and not opt_dim:
                # Only match unitless option text when calc has a known SI unit (skip "100 slave" / "100 mức")
                if re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?(?:\s*[eE][+-]?\d+)?", opt_text.strip()) and math.isclose(
                    opt_num, val, rel_tol=rel_tol, abs_tol=1e-9
                ):
                    matched.append(key)
                    break
            elif math.isclose(opt_num, val, rel_tol=rel_tol, abs_tol=1e-9):
                matched.append(key)
                break
            elif opt_unit in _UNIT_FACTORS and not base_dim:
                # Try scaling val against option SI factor (e.g., calc returned 0.00495s, option says 4.95 ms)
                if math.isclose(opt_num * opt_scale, val, rel_tol=rel_tol, abs_tol=1e-12):
                    matched.append(key)
                    break

    return matched if len(matched) == 1 else None


class VLLMReasoner:
    """Async OpenAI-compatible vLLM client with guided JSON and decoupled python_calc."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.rcfg = cfg["reasoning"]
        self.profile = cfg["active_profile"]
        self.base_url = self.rcfg["vllm_base_url"].rstrip("/")
        self.model_name = self.profile["llm_served_name"]

    async def _chat_json(
        self,
        client: httpx.AsyncClient,
        user_prompt: str,
        json_schema: dict[str, Any],
        max_tokens: int,
        temperature: float = 0.0,
        n: int = 1,
        timeout_s: float = 30.0,
    ) -> list[dict[str, Any]]:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n": n,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ai4i_output", "schema": json_schema},
            },
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = await client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            timeout=max(1.0, timeout_s),
        )
        resp.raise_for_status()
        data = resp.json()
        parsed_choices: list[dict[str, Any]] = []
        for choice in data.get("choices", []):
            content = choice["message"]["content"]
            parsed_choices.append(_parse_json_response(content))
        return parsed_choices

    async def run_calc_prestep(
        self,
        client: httpx.AsyncClient,
        pq: ParsedQuestion,
        retrieval: RetrievalResult,
        max_tokens: int,
        timeout_s: float,
    ) -> tuple[str, Any, str, str]:
        """Linear 2-step calculation: LLM -> guided python_code -> isolated python_calc (1 retry max)."""
        deadline = time.monotonic() + timeout_s
        prompt = build_calc_code_prompt(pq, retrieval.context_text)
        res_list = await self._chat_json(
            client, prompt, CALC_CODE_JSON_SCHEMA, max_tokens=max_tokens, temperature=0.0, n=1, timeout_s=max(1.0, deadline - time.monotonic())
        )
        first = res_list[0]
        code = first.get("python_code", "")
        unit_note = first.get("unit_note", "")
        formula = first.get("formula", "")
        calc_res = python_calc(code, timeout_s=float(self.rcfg.get("python_timeout_seconds", 2.0)))

        if not calc_res.get("ok"):
            rem = deadline - time.monotonic()
            if rem > 2.0:
                retry_prompt = build_calc_code_prompt(
                    pq, retrieval.context_text, previous_error=str(calc_res.get("error", "Execution error"))
                )
                res_retry = await self._chat_json(
                    client, retry_prompt, CALC_CODE_JSON_SCHEMA, max_tokens=max_tokens, temperature=0.0, n=1, timeout_s=rem
                )
                first = res_retry[0]
                code = first.get("python_code", "")
                unit_note = first.get("unit_note", unit_note)
                formula = first.get("formula", formula)
                calc_res = python_calc(code, timeout_s=float(self.rcfg.get("python_timeout_seconds", 2.0)))

        trace = f"Formula: {formula} | Code: {code} | Result: {calc_res}"
        return trace, calc_res.get("value"), unit_note, first.get("reasoning", "")

    async def run_once(
        self,
        client: httpx.AsyncClient,
        pq: ParsedQuestion,
        retrieval: RetrievalResult,
        fast: bool = False,
        n: int = 1,
        timeout_s: float = 30.0,
        precomputed_calc: tuple[str, Any, str, str] | None = None,
    ) -> list[AnswerResult]:
        """Run 1 (or n parallel) decoupled inference pass(es) returning validated AnswerResult list."""
        deadline = time.monotonic() + timeout_s
        valid_keys = set(pq.options.keys())
        max_tokens = 384 if fast else int(self.profile.get("max_cot_tokens", 512))
        temperature = 0.0 if (fast or n == 1) else 0.35

        python_trace = ""
        calc_val: Any = None
        unit_hint = ""
        calc_reasoning = ""
        calc_note = ""

        if pq.is_calc:
            if precomputed_calc is not None:
                python_trace, calc_val, unit_hint, calc_reasoning = precomputed_calc
            else:
                calc_timeout = max(5.0, min(timeout_s * 0.72, deadline - time.monotonic() - 3.5))
                try:
                    python_trace, calc_val, unit_hint, calc_reasoning = await self.run_calc_prestep(
                        client, pq, retrieval, max_tokens=min(max_tokens, 512), timeout_s=calc_timeout
                    )
                except Exception as exc:
                    logger.warning("Calc prestep failed (%s: %s); falling back to direct LLM reasoning.", type(exc).__name__, exc)
                    calc_val = None
            if calc_val is not None:
                calc_note = f"Giá trị tính được từ Python: {calc_val} (ghi chú đơn vị: {unit_hint}). {calc_reasoning}"
                if not pq.options:
                    ans_text = (
                        f"{calc_val} {unit_hint}".strip()
                        if unit_hint and isinstance(calc_val, (int, float))
                        else str(calc_val)
                    )
                    return [
                        AnswerResult(
                            answer=[ans_text],
                            question_type=pq.type,
                            is_calc=True,
                            reasoning=calc_reasoning,
                            python_trace=python_trace,
                            calc_value=str(calc_val),
                            citations=retrieval.citations,
                            evidence=python_trace,
                            confidence="high",
                            book_typo_notes=[c.typo_note for c in retrieval.citations if c.has_book_typo_note],
                        )
                    ]
                if pq.type == "single":
                    det_match = match_calc_to_option(
                        calc_val, pq.options, unit_hint=unit_hint, rel_tol=float(self.rcfg.get("numeric_rel_tol", 0.02))
                    )
                    if det_match is not None:
                        return [
                            AnswerResult(
                                answer=det_match,
                                question_type=pq.type,
                                is_calc=True,
                                reasoning=calc_reasoning,
                                python_trace=python_trace,
                                calc_value=str(calc_val),
                                citations=retrieval.citations,
                                evidence=python_trace,
                                confidence="high",
                                book_typo_notes=[c.typo_note for c in retrieval.citations if c.has_book_typo_note],
                            )
                        ]

        rem_branch = deadline - time.monotonic()
        if rem_branch <= 0.5:
            raise asyncio.TimeoutError("No remaining budget for final reasoning step.")

        # Output Branch A (single or open-ended without options) vs Branch B (multi / tf / single_negated)
        if pq.type == "single" or not pq.options:
            prompt = build_lookup_prompt(
                pq, retrieval.context_text, calc_note=calc_note, has_book_typo_note=retrieval.has_book_typo_note
            )
            raw_list = await self._chat_json(
                client, prompt, LOOKUP_JSON_SCHEMA, max_tokens=max_tokens, temperature=temperature, n=n, timeout_s=rem_branch
            )
            results: list[AnswerResult] = []
            for item in raw_list:
                ans = _canonicalize_answers(item.get("answer", []), valid_keys)
                conf: ConfidenceLevel = item.get("confidence", "medium")
                if conf not in ("high", "medium", "low"):
                    conf = "medium"
                results.append(
                    AnswerResult(
                        answer=ans,
                        question_type=pq.type,
                        is_calc=pq.is_calc,
                        reasoning=item.get("reasoning", calc_reasoning),
                        python_trace=python_trace,
                        calc_value=str(calc_val) if calc_val is not None else None,
                        citations=retrieval.citations,
                        evidence=item.get("evidence", ""),
                        confidence=conf,
                        book_typo_notes=[c.typo_note for c in retrieval.citations if c.has_book_typo_note],
                    )
                )
            return results

        # Branch B: multi | tf | single_negated (option-by-option evaluation)
        prompt = build_option_judgement_prompt(
            pq, retrieval.context_text, calc_note=calc_note, has_book_typo_note=retrieval.has_book_typo_note
        )
        option_schema = build_option_judgement_schema(list(pq.options.keys()))
        branch_b_tokens = 512 if fast else max(512, max_tokens)
        raw_list = await self._chat_json(
            client, prompt, option_schema, max_tokens=branch_b_tokens, temperature=temperature, n=n, timeout_s=rem_branch
        )
        results = []
        for item in raw_list:
            judgements = item.get("judgements", {})
            derived: list[str] = []
            ev_parts: list[str] = []
            for k in pq.options:
                j = judgements.get(k) or judgements.get(k.upper())
                if isinstance(j, dict) and "is_true" in j:
                    is_t = bool(j["is_true"])
                    if (pq.type == "single_negated" and not is_t) or (pq.type != "single_negated" and is_t):
                        derived.append(k)
                    if ev := j.get("evidence"):
                        ev_parts.append(f"{k}: {ev}")
            ans = _canonicalize_answers(derived or item.get("answer", []), valid_keys)
            if pq.type in ("single_negated", "tf") and len(ans) > 1:
                ans = [ans[0]]
            conf = item.get("confidence", "medium")
            if conf not in ("high", "medium", "low"):
                conf = "medium"
            results.append(
                AnswerResult(
                    answer=ans,
                    question_type=pq.type,
                    is_calc=pq.is_calc,
                    reasoning=item.get("reasoning", calc_reasoning),
                    python_trace=python_trace,
                    calc_value=str(calc_val) if calc_val is not None else None,
                    citations=retrieval.citations,
                    evidence=" | ".join(ev_parts)[:500] or item.get("reasoning", ""),
                    confidence=conf,
                    book_typo_notes=[c.typo_note for c in retrieval.citations if c.has_book_typo_note],
                )
            )
        return results
