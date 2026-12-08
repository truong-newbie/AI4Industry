#!/usr/bin/env bash
set -euo pipefail

PROFILE="${MODEL_PROFILE:-16gb_safe}"
LLM_DIR="${AI4I_MODEL_DIR:-/app/models}/llm-4bit"

if [ "$PROFILE" = "24gb_high" ]; then
  GPU_UTIL="0.85"
  MAX_LEN="12288"
else
  GPU_UTIL="0.68"
  MAX_LEN="8192"
fi

echo "[entrypoint] Starting offline vLLM (profile=${PROFILE}, util=${GPU_UTIL}, max_len=${MAX_LEN})..."
python3 -m vllm.entrypoints.openai.api_server \
  --model "${LLM_DIR}" \
  --served-model-name "ai4i-llm" \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype float16 \
  --quantization awq \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --max-model-len "${MAX_LEN}" \
  --disable-log-requests &

VLLM_PID=$!

cleanup() {
  if kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" || true
  fi
}
trap cleanup EXIT

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[entrypoint] vLLM healthy after ${i}s."
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[entrypoint] vLLM process exited unexpectedly." >&2
    exit 1
  fi
  sleep 1
done

exec "$@"
