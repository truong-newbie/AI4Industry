"""Tests for HybridRetriever: [Ghi chú] preservation, referenced_by, sub-figures, and token cap."""

from __future__ import annotations

import pytest

from agent.retrieval import HybridRetriever, estimate_tokens, extract_notes, format_chunk_context
from agent.schemas import ParsedQuestion
from index.build_index import build_dense_text, build_indexes, build_rerank_text


@pytest.fixture(scope="module")
def lexical_retriever() -> HybridRetriever:
    build_indexes(lexical_only=True)
    return HybridRetriever(load_neural=False)


def test_ghi_chu_extraction_across_all_storage_patterns(lexical_retriever: HybridRetriever):
    # c0128: verify_note; c0160 & c0162: context_note; c0164: embed_text tail only; c0411: context_note + links.note
    for cid in ("c0128", "c0160", "c0162", "c0164", "c0411"):
        chunk = lexical_retriever.cid_map[cid]
        formatted, has_typo, typo_note = format_chunk_context(chunk)
        assert has_typo is True, f"{cid} must be flagged as having a [Ghi chú] note"
        assert "[Ghi chú]" in formatted, f"{cid} formatted context missing [Ghi chú]"
        assert len(typo_note) > 10


def test_figure_markdown_sections_extracted_for_dense_and_rerank(lexical_retriever: HybridRetriever):
    # c0123 (Hình 2.21) holds 5 message names in **quan_he_va_luong:** inside chunk["text"]
    c0123 = lexical_retriever.cid_map["c0123"]
    dense_txt = build_dense_text(c0123)
    rerank_txt = build_rerank_text(c0123)
    assert "receive_request" in dense_txt
    assert "send_completed" in dense_txt
    assert "receive_request" in rerank_txt


def test_oversized_parent_p0033_falls_back_to_neighbors(lexical_retriever: HybridRetriever):
    # p0033 has 1919 words (> 1500 cap); expanding a seed inside p0033 must NOT dump all children
    p0033 = lexical_retriever.parents["p0033"]
    assert p0033["words"] > 1500
    seed = p0033["child_ids"][2]
    expanded = lexical_retriever._expand_context([seed], [])
    # Only seed + prev + next (and any links/refs), NOT all 8+ children of p0033
    children_included = [cid for cid in p0033["child_ids"] if cid in expanded]
    assert len(children_included) < len(p0033["child_ids"])


def test_direct_lookup_bang_4_8_pulls_referenced_by_and_subfigure_2_5a(lexical_retriever: HybridRetriever):
    # Bảng 4.8 (c0454) has links=[] and referenced_by=["c0452"]
    pq_table = ParsedQuestion(
        raw_question="Theo Bảng 4.8, mã hàm Modbus nào dùng để đọc thanh ghi?",
        stem="Theo Bảng 4.8, mã hàm Modbus nào dùng để đọc thanh ghi?",
        options={"a": "03", "b": "05", "c": "06", "d": "15"},
    )
    res = lexical_retriever.retrieve(pq_table)
    assert "c0454" in res.chunk_ids
    assert "c0452" in res.chunk_ids

    # Sub-figure "Hình 2.5a" must strip 'a' and resolve to Hình 2.5
    fig_hits = lexical_retriever.direct_ref_lookup("Quan sát Hình 2.5a về truyền bit song song")
    assert fig_hits == [lexical_retriever.ref_index["hinh"]["2.5"]["chunk_id"]]


def test_global_context_token_budget_never_exceeded(lexical_retriever: HybridRetriever):
    pq = ParsedQuestion(
        raw_question="Tính hiệu suất truyền dữ liệu E và kiểm tra cấu trúc mạch vòng tích cực PROFIBUS Modbus Ethernet",
        stem="Tính hiệu suất truyền dữ liệu E và kiểm tra cấu trúc mạch vòng tích cực PROFIBUS Modbus Ethernet",
        options={"a": "0,72", "b": "0,325", "c": "0,413", "d": "0,5"},
        is_calc=True,
    )
    res = lexical_retriever.retrieve(pq)
    max_cap = lexical_retriever.rcfg["max_context_tokens"]
    assert res.context_tokens_est <= max_cap
    assert "formulas_cheatsheet" in res.injected_cards
    assert estimate_tokens(res.context_text) == res.context_tokens_est


def test_markdown_table_linearization_for_horizontal_profibus_table(lexical_retriever: HybridRetriever):
    from agent.retrieval import format_chunk_context

    c0335 = lexical_retriever.cid_map["c0335"]
    formatted, _, _ = format_chunk_context(c0335)
    assert "[Tóm tắt bảng theo từng cột/hàng]" in formatted
    assert "Tốc độ (kbit/s) = 500 => Chiều dài (mét) = 400" in formatted
    assert "Tốc độ (kbit/s) = 1500 => Chiều dài (mét) = 200" in formatted
