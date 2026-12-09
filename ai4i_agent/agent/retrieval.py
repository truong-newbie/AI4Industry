"""Multi-query Hybrid Retrieval (BM25 + Dense + RRF + Rerank + Expansion + Cards)."""

from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any

from agent.schemas import Citation, ParsedQuestion, RetrievalResult, load_config
from index.build_index import build_rerank_text, tokenize_vi

logger = logging.getLogger(__name__)

_TYPO_CUES = ("lỗi in", "giống hệt", "mâu thuẫn", "in nhầm", "sai với chuẩn", "theo chuẩn thực tế")
_REF_PATTERN = re.compile(r"(Hình|Bảng|Mục)\s+(\d+(?:\.\d+)+[a-z]?)", re.IGNORECASE)


def estimate_tokens(text: str, tokenizer: Any = None) -> int:
    """Estimate token count via local HF tokenizer when available, else conservative Vietnamese heuristic."""
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(int(len(text.split()) * 2.2), len(text) // 3)


def extract_notes(chunk: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract ALL [Ghi chú] and [Ngữ cảnh] notes from verify_note, context_note, links, and embed_text."""
    ghi_chu: list[str] = []
    ngu_canh: list[str] = []
    seen: set[str] = set()

    def _add(target: list[str], text: str) -> None:
        clean = text.strip()
        if clean and clean not in seen:
            seen.add(clean)
            target.append(clean)

    if vn := chunk.get("verify_note"):
        _add(ghi_chu, vn)

    for link in chunk.get("links", []):
        if note := link.get("note"):
            _add(ghi_chu, note)

    if cn := chunk.get("context_note"):
        cn_low = cn.lower()
        if any(cue in cn_low for cue in _TYPO_CUES) or f"[Ghi chú] {cn}" in chunk.get("embed_text", ""):
            _add(ghi_chu, cn)
        else:
            _add(ngu_canh, cn)

    # Catch notes present ONLY at the tail of embed_text (e.g., c0164)
    for line in chunk.get("embed_text", "").splitlines():
        s = line.strip()
        if s.startswith("[Ghi chú]"):
            _add(ghi_chu, s[len("[Ghi chú]"):].strip())
        elif s.startswith("[Ngữ cảnh]"):
            _add(ngu_canh, s[len("[Ngữ cảnh]"):].strip())

    return ghi_chu, ngu_canh


def _linearize_markdown_tables(text: str) -> str:
    """Append compact key-value pairs under Markdown tables to prevent 4B column-shift errors."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-\|]+\|\s*$", lines[i + 1]):
            table_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            out.extend(table_lines)
            rows = [
                [cell.strip() for cell in ln.strip().strip("|").split("|")]
                for ln in table_lines
                if not re.match(r"^\s*\|[\s:\-\|]+\|\s*$", ln)
            ]
            if len(rows) >= 2 and 2 <= len(rows[0]) <= 8 and len(rows) <= 16:
                header = rows[0]
                data_rows = rows[1:]
                kv_lines: list[str] = []
                if len(data_rows) == 1 and len(data_rows[0]) == len(header):
                    # Horizontal key-value table (e.g., Bảng 4.1 PROFIBUS speed -> length)
                    row_label = data_rows[0][0]
                    for col_idx in range(1, len(header)):
                        kv_lines.append(f"- {header[0]} = {header[col_idx]} => {row_label} = {data_rows[0][col_idx]}")
                else:
                    for r in data_rows:
                        pairs = [f"{header[c]}: {r[c]}" for c in range(min(len(header), len(r))) if header[c] or r[c]]
                        if pairs:
                            kv_lines.append("- " + " | ".join(pairs))
                if kv_lines:
                    out.append("[Tóm tắt bảng theo từng cột/hàng]")
                    out.extend(kv_lines)
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def format_chunk_context(chunk: dict[str, Any]) -> tuple[str, bool, str]:
    """Format chunk text + linearized tables + preserved [Ghi chú] + [Ngữ cảnh] + [Nguồn] citation."""
    ghi_chu, ngu_canh = extract_notes(chunk)
    parts = [_linearize_markdown_tables(chunk.get("text", "").strip())]
    for note in ghi_chu:
        parts.append(
            f"[Ghi chú] (lỗi in sách — chỉ để giải thích thêm, KHÔNG đổi đáp án nếu đề hỏi theo nguyên văn giáo trình) {note}"
        )
    for note in ngu_canh:
        parts.append(f"[Ngữ cảnh] {note}")
    if cit := chunk.get("citation"):
        parts.append(f"[Nguồn] {cit}")
    return "\n".join(parts), bool(ghi_chu), "; ".join(ghi_chu)


class HybridRetriever:
    """Offline multi-query retriever over Buoc_E_chunks_hoan_chinh + Knowledge Cards."""

    def __init__(self, config_path: str | Path | None = None, load_neural: bool = True) -> None:
        self.cfg = load_config(config_path)
        self.rcfg = self.cfg["retrieval"]
        self.profile = self.cfg["active_profile"]

        data_dir = Path(self.cfg["paths"]["data_dir"])
        cards_dir = Path(self.cfg["paths"]["cards_dir"])
        index_dir = Path(self.cfg["paths"]["index_dir"])

        self.chunks: list[dict[str, Any]] = [
            json.loads(l) for l in (data_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        self.cid_to_idx: dict[str, int] = {c["id"]: i for i, c in enumerate(self.chunks)}
        self.cid_map: dict[str, dict[str, Any]] = {c["id"]: c for c in self.chunks}
        self.parents: dict[str, dict[str, Any]] = {
            p["id"]: p
            for p in (json.loads(l) for l in (data_dir / "parents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
        }
        self.ref_index: dict[str, Any] = json.loads(
            (data_dir / "index_hinh_bang_muc.json").read_text(encoding="utf-8")
        )

        # Knowledge cards
        self.glossary: dict[str, dict[str, Any]] = (
            json.loads((cards_dir / "glossary.json").read_text(encoding="utf-8"))
            if (cards_dir / "glossary.json").exists()
            else {}
        )
        self.tables: list[dict[str, Any]] = (
            json.loads((cards_dir / "tables.json").read_text(encoding="utf-8"))
            if (cards_dir / "tables.json").exists()
            else []
        )
        self.formulas_md: str = (
            (cards_dir / "formulas.md").read_text(encoding="utf-8")
            if (cards_dir / "formulas.md").exists()
            else ""
        )
        self.formulas_cheatsheet: str = self._extract_formulas_cheatsheet()

        # Load BM25
        self.pure_bm25 = None
        self.bm25s_retriever = None
        pure_path = index_dir / "bm25" / "pure_bm25.pkl"
        if pure_path.exists():
            class _CompatUnpickler(pickle.Unpickler):
                def find_class(self, module: str, name: str) -> Any:
                    if module == "__main__" and name == "PurePythonBM25":
                        from index.build_index import PurePythonBM25

                        return PurePythonBM25
                    return super().find_class(module, name)

            with pure_path.open("rb") as f:
                self.pure_bm25 = _CompatUnpickler(f).load()
        bm25s_path = index_dir / "bm25" / "bm25s_store"
        if bm25s_path.exists():
            try:
                import bm25s  # type: ignore

                self.bm25s_retriever = bm25s.BM25.load(str(bm25s_path), load_corpus=False)
            except Exception:
                self.bm25s_retriever = None

        # Optional Dense + Reranker
        self.faiss_index = None
        self.embed_model = None
        self.reranker = None
        self._tokenizer = None
        self.neural_errors: list[str] = []
        self.neural_ready: bool = False
        if load_neural:
            self._init_neural_models(index_dir)

    def _init_neural_models(self, index_dir: Path) -> None:
        # Try loading local tokenizer for accurate token budgeting
        for tok_key in ("llm_model_dir", "embed_model_dir"):
            tdir = Path(self.profile[tok_key])
            if tdir.exists():
                try:
                    from transformers import AutoTokenizer  # type: ignore

                    self._tokenizer = AutoTokenizer.from_pretrained(
                        str(tdir), local_files_only=True, trust_remote_code=False
                    )
                    break
                except Exception:
                    pass

        faiss_path = index_dir / "faiss" / "chunks.index"
        if faiss_path.exists():
            try:
                import faiss  # type: ignore
                import torch  # type: ignore
                from sentence_transformers import SentenceTransformer  # type: ignore

                self.faiss_index = faiss.read_index(str(faiss_path))
                edir = Path(self.profile["embed_model_dir"])
                esrc = str(edir) if edir.exists() else self.profile["embed_model_name"]
                embed_dev = self.profile.get("embed_device", "cpu")
                if embed_dev.startswith("cuda") and not torch.cuda.is_available():
                    embed_dev = "cpu"
                model_kwargs = {"torch_dtype": torch.float16} if embed_dev.startswith("cuda") else {}
                self.embed_model = SentenceTransformer(
                    esrc,
                    device=embed_dev,
                    trust_remote_code=False,
                    model_kwargs=model_kwargs,
                )
            except Exception as exc:
                logger.exception("Failed to initialize FAISS / embedder: %s", exc)
                self.neural_errors.append(f"embedder: {type(exc).__name__}: {exc}")
                self.faiss_index = None
                self.embed_model = None
        else:
            self.neural_errors.append(f"missing_faiss_index: {faiss_path}")

        try:
            from FlagEmbedding import FlagReranker  # type: ignore

            rdir = Path(self.profile["rerank_model_dir"])
            rsrc = str(rdir) if rdir.exists() else self.profile["rerank_model_name"]
            if Path(rsrc).exists() or not self._is_offline():
                rerank_dev = self.profile.get("rerank_device", "cuda")
                use_fp16 = rerank_dev != "cpu"
                self.reranker = FlagReranker(
                    rsrc,
                    use_fp16=use_fp16,
                    devices=[rerank_dev],
                    trust_remote_code=False,
                )
        except Exception as exc:
            logger.exception("Failed to initialize FlagReranker: %s", exc)
            self.neural_errors.append(f"reranker: {type(exc).__name__}: {exc}")
            self.reranker = None

        self.neural_ready = bool(self.faiss_index is not None and self.embed_model is not None)
        if self.rcfg.get("strict_neural", False) and not self.neural_ready:
            raise RuntimeError(f"strict_neural enabled but neural retrieval failed: {self.neural_errors}")

    @staticmethod
    def _is_offline() -> bool:
        import os

        return os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"

    def _extract_formulas_cheatsheet(self) -> str:
        if not self.formulas_md:
            return ""
        marker = "## 1. Bảng tra chi tiết"
        if marker in self.formulas_md:
            return self.formulas_md.split(marker, 1)[0].strip()
        return self.formulas_md[:3000].strip()

    def _expand_glossary_terms(self, text: str) -> str:
        if not self.glossary:
            return ""
        tokens = set(re.findall(r"\b[A-Za-z0-9/+\-]{2,15}\b", text))
        expansions: list[str] = []
        for tok in tokens:
            entry = self.glossary.get(tok) or self.glossary.get(tok.upper())
            if entry:
                full = entry.get("full_name", "")
                aliases = " ".join(entry.get("aliases", []))
                expansions.append(f"{entry.get('abbr', tok)} {full} {aliases}".strip())
        return " ; ".join(expansions)

    def _build_queries(self, pq: ParsedQuestion) -> list[str]:
        queries = [pq.stem.strip()]
        glossary_hint = self._expand_glossary_terms(pq.raw_question)
        if glossary_hint:
            queries.append(f"{pq.stem.strip()} ({glossary_hint})")
        for opt_k, opt_v in pq.options.items():
            if opt_v.strip():
                queries.append(f"{pq.stem.strip()} {opt_k}) {opt_v.strip()}")
        return queries

    def _bm25_search(self, query_text: str, top_k: int) -> list[str]:
        tokens = tokenize_vi(query_text)
        if not tokens:
            return []
        if self.bm25s_retriever is not None:
            results, _ = self.bm25s_retriever.retrieve([tokens], k=min(top_k, len(self.chunks)))
            return [self.chunks[int(i)]["id"] for i in results[0]]
        if self.pure_bm25 is not None:
            hits = self.pure_bm25.query(tokens, top_k=top_k)
            return [self.chunks[idx]["id"] for idx, _ in hits]
        return []

    def _dense_search_batch(self, queries: list[str], top_k: int) -> list[list[str]]:
        if not queries or self.faiss_index is None or self.embed_model is None:
            return []
        import numpy as np

        vecs = self.embed_model.encode(queries, normalize_embeddings=True, batch_size=len(queries), show_progress_bar=False)
        _, ids = self.faiss_index.search(np.asarray(vecs, dtype="float32"), min(top_k, len(self.chunks)))
        return [[self.chunks[int(i)]["id"] for i in row if 0 <= int(i) < len(self.chunks)] for row in ids]

    def _dense_search(self, query_text: str, top_k: int) -> list[str]:
        res = self._dense_search_batch([query_text], top_k)
        return res[0] if res else []

    def direct_ref_lookup(self, text: str) -> list[str]:
        """Resolve explicit mentions of Hình x.y[a-z], Bảng x.y, and Mục x.y via index_hinh_bang_muc.json."""
        matched_ids: list[str] = []
        for kind_raw, ref in _REF_PATTERN.findall(text):
            kind = kind_raw.lower()
            base_ref = re.sub(r"[a-z]$", "", ref)
            if kind == "hình":
                entry = self.ref_index.get("hinh", {}).get(ref) or self.ref_index.get("hinh", {}).get(base_ref)
                if entry and entry["chunk_id"] not in matched_ids:
                    matched_ids.append(entry["chunk_id"])
            elif kind == "bảng":
                entry = self.ref_index.get("bang", {}).get(ref) or self.ref_index.get("bang", {}).get(base_ref)
                if entry and entry["chunk_id"] not in matched_ids:
                    matched_ids.append(entry["chunk_id"])
            elif kind == "mục":
                entry = self.ref_index.get("muc", {}).get(ref) or self.ref_index.get("muc", {}).get(base_ref)
                if entry and entry["chunk_id"] not in matched_ids:
                    matched_ids.append(entry["chunk_id"])
        return matched_ids

    def _rrf_merge(self, ranked_lists: list[list[str]], k: int = 60) -> list[str]:
        scores: dict[str, float] = {}
        for rlist in ranked_lists:
            for rank, cid in enumerate(rlist, start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        return [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

    def _rerank(self, query_text: str, candidate_ids: list[str]) -> list[str]:
        if not candidate_ids:
            return []
        top_n = int(self.profile.get("rerank_top_n", self.rcfg.get("rerank_top_n", 24)))
        candidates = candidate_ids[:top_n]
        if self.reranker is None:
            return candidates
        pairs = [[query_text, build_rerank_text(self.cid_map[cid])] for cid in candidates]
        max_len = int(self.profile.get("rerank_max_length", 512))
        scores = self.reranker.compute_score(pairs, max_length=max_len)
        if isinstance(scores, (int, float)):
            scores = [scores]
        paired = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
        return [cid for cid, _ in paired]

    def _apply_figure_cap(self, ranked_ids: list[str], top_k: int, max_figs: int) -> list[str]:
        selected: list[str] = []
        deferred_figs: list[str] = []
        fig_count = 0
        for cid in ranked_ids:
            c = self.cid_map[cid]
            if c.get("type") == "figure":
                if fig_count < max_figs:
                    selected.append(cid)
                    fig_count += 1
                else:
                    deferred_figs.append(cid)
            else:
                selected.append(cid)
            if len(selected) >= top_k:
                return selected
        for cid in deferred_figs:
            if len(selected) >= top_k:
                break
            selected.append(cid)
        return selected

    def _expand_context(self, seed_ids: list[str], direct_ids: list[str]) -> list[str]:
        """Priority-ordered expansion: direct refs -> seeds -> links/referenced_by -> parent<=1500/+-1."""
        ordered: list[str] = []
        seen: set[str] = set()

        def _push(cid: str | None) -> None:
            if cid and cid in self.cid_map and cid not in seen:
                seen.add(cid)
                ordered.append(cid)

        for cid in direct_ids:
            _push(cid)
        for cid in list(ordered):
            c = self.cid_map[cid]
            for link in c.get("links", []):
                _push(link.get("chunk_id"))
            for ref_cid in c.get("referenced_by", []):
                _push(ref_cid)
        for cid in seed_ids:
            _push(cid)

        # Follow BOTH outbound links and inbound referenced_by for seed chunks as well
        for cid in list(ordered):
            c = self.cid_map[cid]
            for link in c.get("links", []):
                _push(link.get("chunk_id"))
            for ref_cid in c.get("referenced_by", []):
                _push(ref_cid)

        # Small-to-big parent expansion (<=1500 words) or +-1 neighbors
        max_parent_w = int(self.rcfg.get("max_parent_words", 1500))
        for cid in list(seed_ids[:4]):
            c = self.cid_map[cid]
            pid = c.get("parent_id")
            parent = self.parents.get(pid) if pid else None
            if parent and parent.get("words", 9999) <= max_parent_w:
                for child_id in parent.get("child_ids", []):
                    _push(child_id)
            else:
                _push(c.get("prev_id"))
                _push(c.get("next_id"))

        return ordered

    def _select_cards(self, pq: ParsedQuestion, selected_cids: list[str]) -> tuple[list[str], list[str]]:
        blocks: list[str] = []
        card_names: list[str] = []
        if pq.is_calc and self.formulas_cheatsheet:
            blocks.append(self.formulas_cheatsheet)
            card_names.append("formulas_cheatsheet")

        # Include matched structured tables if any selected chunk is a table not fully covered
        selected_set = set(selected_cids)
        for t in self.tables:
            if t["chunk_id"] in selected_set and t.get("bang_key"):
                card_names.append(f"table:{t['bang_key']}")

        glossary_line = self._expand_glossary_terms(pq.raw_question)
        if glossary_line:
            blocks.append(f"[Thuật ngữ liên quan] {glossary_line}")
            card_names.append("glossary")
        return blocks, card_names

    def retrieve(self, pq: ParsedQuestion) -> RetrievalResult:
        """Execute multi-query hybrid retrieval with strict global token budget."""
        queries = self._build_queries(pq)
        top_bm25 = int(self.rcfg.get("top_k_bm25", 30))
        top_dense = int(self.rcfg.get("top_k_dense", 30))

        ranked_lists: list[list[str]] = []
        for q in queries:
            b_hits = self._bm25_search(q, top_bm25)
            if b_hits:
                ranked_lists.append(b_hits)
        for d_hits in self._dense_search_batch(queries, top_dense):
            if d_hits:
                ranked_lists.append(d_hits)

        merged = self._rrf_merge(ranked_lists, k=int(self.rcfg.get("rrf_k", 60)))
        reranked = self._rerank(pq.raw_question, merged)
        top_k_seeds = self._apply_figure_cap(
            reranked,
            top_k=int(self.rcfg.get("final_top_k", 8)),
            max_figs=int(self.rcfg.get("max_figure_chunks", 3)),
        )
        direct_ids = self.direct_ref_lookup(pq.raw_question)
        candidate_order = self._expand_context(top_k_seeds, direct_ids)

        card_blocks, card_names = self._select_cards(pq, candidate_order)
        max_tokens = int(self.rcfg.get("max_context_tokens", 3500))
        cards_tokens = sum(estimate_tokens(b, self._tokenizer) + 4 for b in card_blocks)
        while card_blocks and cards_tokens > max(0, max_tokens - 600):
            card_blocks.pop(0)
            if card_names:
                card_names.pop(0)
            cards_tokens = sum(estimate_tokens(b, self._tokenizer) + 4 for b in card_blocks)
        chunk_budget = max(0, max_tokens - cards_tokens)

        chosen_blocks: list[str] = []
        chosen_ids: list[str] = []
        citations: list[Citation] = []
        any_typo = False
        used_tokens = 0

        for cid in candidate_order:
            c = self.cid_map[cid]
            block, has_typo, typo_note = format_chunk_context(c)
            header = f"--- CHUNK {cid} ({c.get('breadcrumb', '')}) ---\n"
            full_block = header + block
            tok = estimate_tokens(full_block, self._tokenizer) + 4
            if used_tokens + tok > chunk_budget:
                if not chosen_blocks and chunk_budget > 40:
                    # Truncate first chunk to strictly stay under max_tokens
                    max_chars = max(120, (chunk_budget - 4) * 3)
                    full_block = full_block[:max_chars]
                    tok = estimate_tokens(full_block, self._tokenizer) + 4
                else:
                    continue
            chosen_blocks.append(full_block)
            chosen_ids.append(cid)
            used_tokens += tok
            if has_typo:
                any_typo = True
            citations.append(
                Citation(
                    chunk_id=cid,
                    citation=c.get("citation", ""),
                    page_print=list(c.get("page_print", [])),
                    page_pdf=list(c.get("page_pdf", [])),
                    section=c.get("breadcrumb", ""),
                    has_book_typo_note=has_typo,
                    typo_note=typo_note,
                )
            )
            if used_tokens >= chunk_budget:
                break

        all_blocks = card_blocks + chosen_blocks
        context_text = "\n\n".join(all_blocks)
        return RetrievalResult(
            context_text=context_text,
            chunk_ids=chosen_ids,
            citations=citations,
            has_book_typo_note=any_typo,
            injected_cards=card_names,
            context_tokens_est=estimate_tokens(context_text, self._tokenizer),
        )
