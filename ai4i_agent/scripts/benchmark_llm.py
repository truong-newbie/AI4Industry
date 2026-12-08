"""Benchmark candidate <=7.00B 4-bit LLMs on Colab Pro with strict safetensors param assertion."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.pipeline import AnswerEngine
from agent.schemas import serialize_question


def count_safetensors_params(model_dir: Path) -> int:
    """Count exact parameter elements from safetensors headers/index (fails if >7B)."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_files = sorted({model_dir / fname for fname in data.get("weight_map", {}).values()})
    else:
        weight_files = sorted(model_dir.glob("*.safetensors"))

    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files found under {model_dir} to verify parameter count.")

    from safetensors import safe_open  # type: ignore

    total = 0
    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                n_elem = 1
                for dim in shape:
                    n_elem *= int(dim)
                total += n_elem
    return total


def assert_under_7b(model_dir: str | Path, max_params: int = 7_000_000_000) -> int:
    """Enforce competition <=7.00B total parameter limit programmatically."""
    total = count_safetensors_params(Path(model_dir))
    if total > max_params:
        raise AssertionError(f"Model in {model_dir} has {total:,} params (> {max_params:,} hard limit)!")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify <=7B params and benchmark AnswerEngine.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--dev", default="ai4i_agent/eval/dev.jsonl")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    engine = AnswerEngine(config_path=args.config, load_neural=True)
    llm_dir = Path(engine.cfg["active_profile"]["llm_model_dir"])
    if llm_dir.exists():
        total_params = assert_under_7b(llm_dir, int(engine.cfg["active_profile"]["max_total_params"]))
        print(f"[PASS] Verified model param count: {total_params:,} <= 7,000,000,000")

    items = [json.loads(l) for l in Path(args.dev).read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    correct = 0
    latencies: list[float] = []
    for item in items:
        raw = serialize_question(item["question"], item["options"])
        t0 = time.perf_counter()
        res = engine.answer(raw)
        latencies.append(time.perf_counter() - t0)
        if sorted(res.answer) == sorted(a.lower() for a in item["answer"]):
            correct += 1

    n = max(1, len(items))
    print(json.dumps({
        "profile": engine.cfg["active_profile_name"],
        "tested": len(items),
        "accuracy": round(correct / n, 4),
        "avg_latency_s": round(sum(latencies) / n, 2),
        "max_latency_s": round(max(latencies) if latencies else 0.0, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
