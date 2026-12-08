"""Benchmark candidate <=7.00B 4-bit LLMs on Colab Pro with strict safetensors param assertion."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.pipeline import AnswerEngine
from agent.schemas import serialize_question


def _estimate_dense_transformer_params(cfg: dict) -> int:
    """Rough lower-bound architectural parameter count from HF config.json."""
    h = int(cfg.get("hidden_size") or 0)
    layers = int(cfg.get("num_hidden_layers") or 0)
    inter = int(cfg.get("intermediate_size") or 0)
    vocab = int(cfg.get("vocab_size") or 0)
    if not (h and layers and inter and vocab):
        return 0
    n_heads = int(cfg.get("num_attention_heads") or 1)
    n_kv = int(cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(cfg.get("head_dim") or (h // max(1, n_heads)))
    q_proj = h * (n_heads * head_dim)
    k_proj = h * (n_kv * head_dim)
    v_proj = h * (n_kv * head_dim)
    o_proj = (n_heads * head_dim) * h
    mlp = 3 * h * inter  # gate + up + down
    per_layer = q_proj + k_proj + v_proj + o_proj + mlp + 2 * h
    embed = vocab * h
    lm_head = 0 if cfg.get("tie_word_embeddings", False) else vocab * h
    return embed + lm_head + layers * per_layer


def count_safetensors_params(model_dir: Path) -> int:
    """Count logical parameter count from safetensors (unpacking 4-bit AWQ/GPTQ qweight) + config.json check."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_files = sorted({model_dir / fname for fname in data.get("weight_map", {}).values()})
    else:
        weight_files = sorted(model_dir.glob("*.safetensors"))

    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files found under {model_dir} to verify parameter count.")

    cfg_path = model_dir / "config.json"
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    qcfg = hf_cfg.get("quantization_config") or {}
    bits = int(qcfg.get("bits", 4)) if qcfg else 16

    from safetensors import safe_open  # type: ignore

    quant_meta_suffixes = (".qzeros", ".scales", ".g_idx", ".zero_point", ".weight_scale", ".weight_zero_point")
    total = 0
    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith(quant_meta_suffixes):
                    continue
                sl = f.get_slice(key)
                shape = sl.get_shape()
                n_elem = 1
                for dim in shape:
                    n_elem *= int(dim)
                if key.endswith(".qweight") or ".qweight." in key:
                    dtype_s = str(sl.get_dtype()).upper()
                    storage_bits = 32 if "32" in dtype_s else (16 if "16" in dtype_s else 8)
                    pack_factor = max(1, storage_bits // max(1, bits))
                    n_elem *= pack_factor
                total += n_elem

    arch_est = _estimate_dense_transformer_params(hf_cfg)
    return max(total, arch_est)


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
