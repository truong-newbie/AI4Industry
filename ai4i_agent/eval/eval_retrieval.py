"""Evaluate HybridRetriever Recall@K, MRR, and empirical latency on eval/dev.jsonl."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.retrieval import HybridRetriever
from agent.schemas import ParsedQuestion, serialize_question


def evaluate_retrieval(
    dev_path: str | Path,
    config_path: str | Path | None = None,
    top_k: int = 8,
    lexical_only: bool = False,
) -> dict:
    retriever = HybridRetriever(config_path=config_path, load_neural=not lexical_only)
    items = [json.loads(l) for l in Path(dev_path).read_text(encoding="utf-8").splitlines() if l.strip()]

    hits = 0
    mrr_sum = 0.0
    latencies: list[float] = []
    for item in items:
        opts = item.get("options", {})
        if isinstance(opts, list):
            labels = ["a", "b", "c", "d", "e", "f"]
            opt_dict = {labels[i]: v for i, v in enumerate(opts)}
        else:
            opt_dict = opts
        raw = serialize_question(item["question"], opt_dict)
        pq = ParsedQuestion(
            raw_question=raw,
            stem=item["question"],
            options=opt_dict,
            type=item.get("type", "single"),
            is_calc=bool(item.get("is_calc", False)),
        )
        t0 = time.perf_counter()
        res = retriever.retrieve(pq)
        latencies.append(time.perf_counter() - t0)

        gold = set(item.get("gold_chunk_ids", []))
        top_ids = res.chunk_ids[:top_k]
        if gold & set(res.chunk_ids):
            hits += 1
        for rank, cid in enumerate(res.chunk_ids, start=1):
            if cid in gold:
                mrr_sum += 1.0 / rank
                break

    n = max(1, len(items))
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0
    return {
        "total_questions": len(items),
        f"recall@{top_k}_expanded": round(hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "p95_latency_s": round(p95, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval Recall@K and latency.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--dev", required=True, help="Path to dev.jsonl")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()
    report = evaluate_retrieval(args.dev, args.config, args.top_k, args.lexical_only)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
