"""Build offline BM25 and dense FAISS indexes from Buoc_E_chunks_hoan_chinh/chunks.jsonl."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

from agent.schemas import load_config

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ_/\.\-]+")


def tokenize_vi(text: str) -> list[str]:
    """Simple, deterministic Vietnamese + technical-code tokenizer for BM25."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def extract_figure_markdown_sections(text: str, section_names: tuple[str, ...]) -> str:
    """Extract bulleted markdown sub-fields (e.g., **chi_tiet_theo_loai:**) from figure chunk text."""
    lines = text.splitlines()
    captured: list[str] = []
    active = False
    for line in lines:
        m = re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+):\*\*\s*(.*)$", line)
        if m:
            key = m.group(1)
            val = m.group(2).strip()
            active = key in section_names
            if active and val and val.lower() not in ("không áp dụng.", "không có."):
                captured.append(f"{key}: {val}")
            continue
        if active:
            if line.strip():
                captured.append(line.strip())
    return "\n".join(captured).strip()


def build_dense_text(chunk: dict[str, Any]) -> str:
    """Use compact embed_text; for figure chunks append diagram flow/component details."""
    base = chunk.get("embed_text", "")
    if chunk.get("type") == "figure":
        extra = extract_figure_markdown_sections(
            chunk.get("text", ""),
            ("cac_thanh_phan", "quan_he_va_luong", "chi_tiet_theo_loai"),
        )
        if extra:
            return f"{base}\n{extra}"
    return base


def build_bm25_text(chunk: dict[str, Any]) -> str:
    """BM25 indexes embed_text, plus full text for figure chunks (protocol tables/labels)."""
    base = chunk.get("embed_text", "")
    if chunk.get("type") == "figure":
        return f"{base}\n{chunk.get('text', '')}"
    return base


def build_rerank_text(chunk: dict[str, Any]) -> str:
    """Reranker scores embed_text plus parsed chi_tiet_theo_loai & quan_he_va_luong sections."""
    base = chunk.get("embed_text", "")
    if chunk.get("type") == "figure":
        extra = extract_figure_markdown_sections(
            chunk.get("text", ""),
            ("chi_tiet_theo_loai", "quan_he_va_luong"),
        )
        if extra:
            return f"{base}\n{extra}"
    return base


class PurePythonBM25:
    """Lightweight deterministic BM25 index (zero external C/wheel dependency)."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_lens = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.doc_tfs = [Counter(d) for d in docs_tokens]
        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for tok in tf:
                df[tok] += 1
        self.idf = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def query(self, query_tokens: list[str], top_k: int = 30) -> list[tuple[int, float]]:
        q_terms = set(query_tokens)
        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (f * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def build_indexes(config_path: str | None = None, lexical_only: bool = False) -> dict[str, Any]:
    """Build BM25 and (optionally) dense FAISS indexes from chunks.jsonl."""
    cfg = load_config(config_path)
    data_dir = Path(cfg["paths"]["data_dir"])
    index_dir = Path(cfg["paths"]["index_dir"])
    bm25_dir = index_dir / "bm25"
    faiss_dir = index_dir / "faiss"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    faiss_dir.mkdir(parents=True, exist_ok=True)

    chunks = [
        json.loads(line)
        for line in (data_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunk_ids = [c["id"] for c in chunks]
    (index_dir / "chunk_ids.json").write_text(json.dumps(chunk_ids, ensure_ascii=False), encoding="utf-8")

    # 1. BM25 index (prefer bm25s if available, always write pure-python fallback index too)
    bm25_texts = [build_bm25_text(c) for c in chunks]
    docs_tokens = [tokenize_vi(t) for t in bm25_texts]
    try:
        from index.build_index import PurePythonBM25 as _PkgPurePythonBM25
    except ImportError:
        _PkgPurePythonBM25 = PurePythonBM25
    _PkgPurePythonBM25.__module__ = "index.build_index"
    pure_bm25 = _PkgPurePythonBM25(docs_tokens)
    with (bm25_dir / "pure_bm25.pkl").open("wb") as f:
        pickle.dump(pure_bm25, f)

    bm25_backend = "pure_python"
    try:
        import bm25s  # type: ignore

        retriever = bm25s.BM25()
        retriever.index(docs_tokens)
        retriever.save(str(bm25_dir / "bm25s_store"))
        bm25_backend = "bm25s"
    except ImportError:
        pass

    # 2. Dense FAISS index
    dense_built = False
    if not lexical_only:
        try:
            import os

            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_FLAX", "0")
            os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            import faiss  # type: ignore
            import numpy as np
            import torch  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore

            profile = cfg["active_profile"]
            local_dir = Path(profile["embed_model_dir"])
            model_source = str(local_dir) if local_dir.exists() else profile["embed_model_name"]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_kwargs = {"torch_dtype": torch.float16} if device.startswith("cuda") else {}
            model = SentenceTransformer(
                model_source, device=device, trust_remote_code=False, model_kwargs=model_kwargs
            )
            dense_texts = [build_dense_text(c) for c in chunks]
            batch_size = 4 if device.startswith("cuda") else 16
            embs = model.encode(
                dense_texts, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False
            )
            embs_np = np.asarray(embs, dtype="float32")
            index = faiss.IndexFlatIP(embs_np.shape[1])
            index.add(embs_np)
            faiss.write_index(index, str(faiss_dir / "chunks.index"))
            dense_built = True
        except ImportError as exc:
            print(f"[build_index] Dense FAISS skipped (missing package: {exc})")

    return {
        "chunks_indexed": len(chunks),
        "bm25_backend": bm25_backend,
        "dense_built": dense_built,
        "index_dir": str(index_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline BM25 + FAISS indexes.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--lexical-only", action="store_true", help="Build BM25 only (CPU smoke mode)")
    args = parser.parse_args()
    stats = build_indexes(args.config, lexical_only=args.lexical_only)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
