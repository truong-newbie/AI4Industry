"""Tests for parser edge cases, SI/bitstring matching, and end-to-end watchdog cancellation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.aggregator import AnytimeAggregator, can_early_return
from agent.parser import parse_question
from agent.reasoner import VLLMReasoner, match_calc_to_option
from agent.schemas import AnswerResult, Citation, ParsedQuestion, RetrievalResult, load_config


def test_parser_inline_options_negation_and_calc_gating():
    # Inline options from PhoBien_TheLe slide
    q1 = "Chuẩn mạng nào sử dụng cấu trúc hình sao và cáp xoắn cặp? a) 10BASE-T b) 10BASE2 c) 10BASE5 d) Token Ring"
    p1 = parse_question(q1)
    assert p1.type == "single"
    assert p1.is_calc is False
    assert p1.options == {"a": "10BASE-T", "b": "10BASE2", "c": "10BASE5", "d": "Token Ring"}

    # Technical term "sai lệch" must NOT trigger single_negated; "kbit/s" alone must NOT trigger is_calc
    q2 = "Mạng Foundation Fieldbus H1 tốc độ 31,25 kbit/s chống sai lệch truyền dẫn bằng chuẩn nào?\na) IEC 61158-2\nb) RS-232\nc) Token Ring\nd) AS-i"
    p2 = parse_question(q2)
    assert p2.type == "single"
    assert p2.has_negation_cue is False
    assert p2.is_calc is False

    # Genuine phrase negation
    q3 = "Phát biểu nào sau đây SAI về PROFIBUS-DP?\na) Dùng truyền thông chu kỳ\nb) Tốc độ tới 12 Mbit/s\nc) Luôn dùng cáp quang bắt buộc\nd) Hỗ trợ Master/Slave"
    p3 = parse_question(q3)
    assert p3.type == "single_negated"
    assert p3.has_negation_cue is True

    # Hybrid calc + multi-select
    q4 = "Với tốc độ 1 Mbit/s và CSMA/CA, hãy tính và chọn TẤT CẢ các khẳng định đúng:\na) T_B = 1 µs\nb) Chiều dài dây tối đa 100 m\nc) Bắt buộc khung tối thiểu 64 byte\nd) Không phụ thuộc k"
    p4 = parse_question(q4)
    assert p4.type == "multi"
    assert p4.is_calc is True


def test_deterministic_si_and_bitstring_matcher():
    opts = {"a": "3,2 ms", "b": "4,95 ms", "c": "6,45 ms", "d": "10 ms"}
    # python_calc returns seconds (0.00495) while option is in ms ("4,95 ms")
    assert match_calc_to_option(0.00495, opts, unit_hint="s") == ["b"]

    bit_opts = {"a": "01111111", "b": "01111101", "c": "11111101", "d": "00111101"}
    assert match_calc_to_option("01111101", bit_opts) == ["b"]


def test_guarded_early_return_blocks_typo_traps():
    pq = parse_question("Token Ring sử dụng chuẩn IEEE nào?\na) 802.4\nb) 802.5\nc) 802.3\nd) 802.11")
    ctx = "Token Ring (chuẩn IEEE 802.4) [Ghi chú] Sách ghi Token Ring là 802.4 nhưng thực tế là 802.5."
    ret_typo = RetrievalResult(context_text=ctx, chunk_ids=["c0128"], has_book_typo_note=True)
    fb = AnswerResult(answer=["a"], evidence="Token Ring (chuẩn IEEE 802.4)", confidence="high")
    assert can_early_return(pq, ret_typo, fb) is False

    ret_clean = RetrievalResult(context_text=ctx, chunk_ids=["c0128"], has_book_typo_note=False)
    assert can_early_return(pq, ret_clean, fb) is True


def test_end_to_end_watchdog_returns_fallback_and_cancels_slow_voting():
    seen_calls: list[int] = []

    class _MockVLLMHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            n = body.get("n", 1)
            seen_calls.append(n)
            if n == 1:
                # Fast fallback succeeds quickly
                resp = {
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "reasoning": "Fallback match",
                                "chunk_id": "c0128",
                                "evidence": "Token Ring (chuẩn IEEE 802.4)",
                                "confidence": "medium",
                                "answer": ["a"],
                            })
                        }
                    }]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                # Slow n=3 voting triggers watchdog
                time.sleep(3.0)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cfg = load_config()
        cfg["reasoning"]["vllm_base_url"] = f"http://127.0.0.1:{port}/v1"
        cfg["reasoning"]["deadline_seconds"] = 1.4
        cfg["reasoning"]["min_voting_remaining_seconds"] = 0.2
        reasoner = VLLMReasoner(cfg)
        agg = AnytimeAggregator(reasoner, cfg)

        pq = parse_question("Phát biểu nào đúng?\na) Ý A\nb) Ý B\nc) Ý C\nd) Ý D")
        pq.has_negation_cue = True  # block early return so n=3 triggers
        pq.type = "single"
        ret = RetrievalResult(context_text="Ngữ cảnh ngắn", chunk_ids=["c0001"], citations=[Citation(chunk_id="c0001", citation="tr.1")])

        t0 = time.monotonic()
        res = asyncio.run(agg.solve_with_watchdog(pq, ret, start_monotonic=t0))
        elapsed = time.monotonic() - t0
        assert res.used_fallback is True
        assert res.answer == ["a"]
        assert elapsed < 2.2
        assert seen_calls == [1, 3]
    finally:
        server.shutdown()
        server.server_close()


def test_review_fixes_parser_matcher_branch_b_and_degraded_fallback():
    # 1. Inline 'a)' in stem must not hijack line-start options
    q_inline_stem = "Theo mục a) của chuẩn ISO, phát biểu nào đúng?\na) Ý 1\nb) Ý 2\nc) Ý 3\nd) Ý 4"
    pq_inline = parse_question(q_inline_stem)
    assert pq_inline.options == {"a": "Ý 1", "b": "Ý 2", "c": "Ý 3", "d": "Ý 4"}
    assert "mục a)" in pq_inline.stem

    # 2. Word-boundary and cross-dimension guards in match_calc_to_option
    assert match_calc_to_option(100, {"a": "100 slave", "b": "200 slave"}, unit_hint="s") is None
    assert match_calc_to_option(100, {"a": "100 mức", "b": "200 mức"}, unit_hint="m") is None
    assert match_calc_to_option(4.95, {"a": "4,95 ms", "b": "10 ms"}, unit_hint="m") is None

    # 3. Degraded fallback on unreachable vLLM returns safe AnswerResult instead of crashing
    cfg = load_config()
    cfg["reasoning"]["vllm_base_url"] = "http://127.0.0.1:9/v1"
    cfg["reasoning"]["deadline_seconds"] = 2.0
    agg = AnytimeAggregator(VLLMReasoner(cfg), cfg)
    pq = parse_question("Câu hỏi kiểm tra lỗi?\na) Đáp án A\nb) Đáp án B")
    ret = RetrievalResult(context_text="Ngữ cảnh", chunk_ids=["c0001"], citations=[Citation(chunk_id="c0001", citation="tr.1")])
    degraded = asyncio.run(agg.solve_with_watchdog(pq, ret, start_monotonic=time.monotonic()))
    assert degraded.used_fallback is True
    assert degraded.confidence == "low"
    assert degraded.answer == ["a"]

    # 4. Salvage truncated JSON when answer was already emitted before max_tokens cutoff
    from agent.reasoner import _parse_json_response

    truncated = '{"answer": ["c"], "confidence": "high", "chunk_id": "c0100", "evidence": "Truncated mid-sentence'
    salvaged = _parse_json_response(truncated)
    assert salvaged["answer"] == ["c"]
    assert salvaged["confidence"] == "high"
    assert salvaged["chunk_id"] == "c0100"

    # 5. Salvage truncated Branch B judgements JSON & verify judgements precedes answer in schema
    from agent.prompts import build_lookup_prompt, build_option_judgement_schema

    schema_keys = list(build_option_judgement_schema(["a", "b", "c", "d"])["properties"].keys())
    assert schema_keys.index("judgements") < schema_keys.index("answer")
    trunc_b = '{"judgements": {"a": {"is_true": true, "evidence": "ok"}, "b": {"is_true": false, "evidence": "sai"}, "c": {"is_true": true, "evidence": "cut'
    salv_b = _parse_json_response(trunc_b)
    assert salv_b["judgements"]["a"]["is_true"] is True
    assert salv_b["judgements"]["b"]["is_true"] is False
    assert salv_b["judgements"]["c"]["is_true"] is True

    # 6. Deterministic calc early return & book typo alert prompt
    pq_calc = parse_question("Cho I = 110101 và G = 1011. Phần dư CRC bằng bao nhiêu?\na) 101\nb) 110\nc) 111\nd) 001")
    ret_ok = RetrievalResult(context_text="CRC context", chunk_ids=["c0169"], has_book_typo_note=False)
    fb_det = AnswerResult(
        answer=["c"], is_calc=True, python_trace="Result: {'ok': True, 'value': '111'}",
        evidence="Result: {'ok': True, 'value': '111'}", confidence="high",
    )
    assert can_early_return(pq_calc, ret_ok, fb_det) is True
    fb_nondet = fb_det.model_copy(update={"evidence": "LLM guessed"})
    assert can_early_return(pq_calc, ret_ok, fb_nondet) is False

    typo_prompt = build_lookup_prompt(pq, "ctx", has_book_typo_note=True)
    assert "[CẢNH BÁO SÁCH IN NHẦM]" in typo_prompt

    # 7. Hardened parser formats + open-ended question + real-world typo cue
    pq_paren = parse_question("Chọn chuẩn đúng:\n(a) 10BASE-T\n(b) RS-485\n(c) CAN\n(d) AS-i")
    assert pq_paren.options == {"a": "10BASE-T", "b": "RS-485", "c": "CAN", "d": "AS-i"}
    pq_colon_nospace = parse_question("Chọn chuẩn:\nA.10BASE-T\nB: RS-485\nC - Token Bus")
    assert pq_colon_nospace.options == {"a": "10BASE-T", "b": "RS-485", "c": "Token Bus"}

    from agent.reasoner import _canonicalize_answers

    assert _canonicalize_answers(["100 m"], set()) == ["100 m"]
    pq_open = parse_question("Tính thời gian bit ở tốc độ 1 Mbit/s?")
    assert pq_open.options == {}
    assert pq_open.is_calc is True
    assert "Câu hỏi MỞ" in build_lookup_prompt(pq_open, "ctx")

    pq_rw = parse_question("Theo chuẩn thực tế, Token Ring ứng IEEE nào?\na) 802.4\nb) 802.5")
    assert "[CHÚ Ý]: Câu hỏi yêu cầu theo chuẩn thực tế" in build_lookup_prompt(pq_rw, "ctx", has_book_typo_note=True)

    # 8. Header/footer explicit question-type tags + manual question_type override
    q_footer_multi = "Các giao thức dùng RS-485 gồm:\na) PROFIBUS-DP\nb) Modbus RTU\nc) Ethernet\nd) AS-i\n(Chọn nhiều đáp án)"
    pq_fm = parse_question(q_footer_multi)
    assert pq_fm.type == "multi"
    assert pq_fm.options["d"] == "AS-i"

    q_header_tf_4 = "[Loại: Đúng - Sai]\na) Ý 1\nb) Ý 2\nc) Ý 3\nd) Ý 4"
    pq_htf4 = parse_question(q_header_tf_4)
    assert pq_htf4.type == "multi"
    assert pq_htf4.stem == ""

    q_header_mc_neg = "[Trắc nghiệm] Phát biểu nào SAI về CAN?\na) A\nb) B"
    assert parse_question(q_header_mc_neg).type == "single_negated"

    # Explicit override beats heuristic
    assert parse_question("Câu hỏi bất kỳ?\na) A\nb) B\nc) C\nd) D", question_type="multi").type == "multi"

    # 9. Implicit calculation & multi cues from 82Q benchmark
    assert parse_question("Những cấu hình nào được xếp vào kiểu cấu trúc đường thẳng?\na) A\nb) B").type == "multi"
    assert parse_question("Với tốc độ truyền 500 kbit/s, thời gian bit là 2 µs.\na) Đúng\nb) Sai").is_calc is True
    assert parse_question("Để biểu diễn một màu trong số 16 màu cần bao nhiêu bit?\na) 2\nb) 4").is_calc is True
