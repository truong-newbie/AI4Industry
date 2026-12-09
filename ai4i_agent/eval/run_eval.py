"""End-to-end stratified evaluation runner for AI4Industry 2026."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from agent.pipeline import AnswerEngine
from agent.schemas import serialize_question


def run_evaluation(
    dev_path: str | Path,
    config_path: str | Path | None = None,
    out_path: str | Path | None = None,
    limit: int | None = None,
    resume: bool = False,
) -> dict:
    engine = AnswerEngine(config_path=config_path, load_neural=True)
    engine.warmup()

    items = [json.loads(l) for l in Path(dev_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit is not None:
        items = items[:limit]

    existing_records: dict[str, dict] = {}
    out_p = Path(out_path) if out_path else None
    if out_p:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if resume and out_p.exists():
            for line in out_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing_records[str(rec["id"])] = rec

    records: list[dict] = []
    buckets: dict[str, list[bool]] = defaultdict(list)
    latencies: list[float] = []
    fallback_count = 0
    retrieval_hits = 0

    out_fh = out_p.open("a" if (resume and out_p and out_p.exists()) else "w", encoding="utf-8") if out_p else None
    try:
        for idx, item in enumerate(items, start=1):
            qid = str(item["id"])
            if qid in existing_records:
                rec = existing_records[qid]
                ok = bool(rec["correct"])
                ret_hit = bool(rec["retrieval_hit"])
                used_fb = bool(rec["used_fallback"])
                lat = float(rec["latency_s"])
            else:
                raw = serialize_question(item["question"], item["options"])
                res = engine.answer(raw)
                pred = sorted(a.lower() for a in res.answer)
                gold = sorted(a.lower() for a in item["answer"])
                ok = pred == gold
                gold_chunks = set(item.get("gold_chunk_ids", []))
                got_chunks = {c.chunk_id for c in res.citations}
                ret_hit = bool(gold_chunks & got_chunks) if gold_chunks else True
                used_fb = res.used_fallback
                lat = res.latency_s
                rec = {
                    "id": item["id"],
                    "correct": ok,
                    "pred": pred,
                    "gold": gold,
                    "retrieval_hit": ret_hit,
                    "latency_s": lat,
                    "used_fallback": used_fb,
                    "question_type_pred": res.question_type,
                    "question_type_gold": item.get("type"),
                    "is_calc_pred": res.is_calc,
                    "is_calc_gold": item.get("is_calc"),
                    "python_trace": res.python_trace,
                    "citations": [c.chunk_id for c in res.citations],
                }
                if out_fh:
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()

            records.append(rec)
            buckets["overall"].append(ok)
            buckets[f"type:{item.get('type', 'single')}"].append(ok)
            if item.get("is_calc"):
                buckets["is_calc"].append(ok)
            if item.get("is_book_typo"):
                buckets["is_book_typo"].append(ok)
            if ret_hit:
                retrieval_hits += 1
            if used_fb:
                fallback_count += 1
            latencies.append(lat)

            if idx % 10 == 0 or idx == len(items):
                acc_so_far = sum(buckets["overall"]) / len(buckets["overall"])
                print(f"[eval] {idx}/{len(items)} done | acc={acc_so_far:.3f} | fb={fallback_count}/{idx}", flush=True)
    finally:
        if out_fh:
            out_fh.close()

    lat_s = sorted(latencies)
    n = max(1, len(items))
    summary = {
        "total": len(items),
        "retrieval_hit_rate": round(retrieval_hits / n, 4),
        "fallback_rate": round(fallback_count / n, 4),
        "p50_latency_s": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "p95_latency_s": round(lat_s[int(0.95 * (len(lat_s) - 1))], 3) if lat_s else 0.0,
        "max_latency_s": round(max(lat_s), 3) if lat_s else 0.0,
        "accuracy_by_bucket": {k: round(sum(v) / len(v), 4) for k, v in sorted(buckets.items())},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full end-to-end evaluation on dev.jsonl.")
    parser.add_argument("--dev", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    summary = run_evaluation(args.dev, args.config, args.out, args.limit, resume=args.resume)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
