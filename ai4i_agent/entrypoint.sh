#!/usr/bin/env bash
set -euo pipefail

PROFILE="${MODEL_PROFILE:-16gb_safe}"
if [ "$PROFILE" = "auto" ]; then
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo "0")
  if [ -n "$VRAM_MB" ] && [ "$VRAM_MB" -ge 20000 ] 2>/dev/null; then
    PROFILE="24gb_high"
  else
    PROFILE="16gb_safe"
  fi
fi
export MODEL_PROFILE="$PROFILE"
LLM_DIR="${AI4I_MODEL_DIR:-/app/models}/llm-4bit"

if [ "$PROFILE" = "24gb_high" ]; then
  GPU_UTIL="0.78"
  MAX_LEN="12288"
else
  GPU_UTIL="0.60"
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
  --max-num-seqs 4 \
  --disable-log-requests &

VLLM_PID=$!

APP_PID=""
cleanup() {
  if [ -n "$APP_PID" ] && kill -0 "$APP_PID" 2>/dev/null; then
    kill "$APP_PID" || true
  fi
  if kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" || true
  fi
}
trap cleanup EXIT INT TERM

HEALTHY=0
for i in $(seq 1 240); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" >/dev/null 2>&1; then
    echo "[entrypoint] vLLM healthy after ${i}s."
    HEALTHY=1
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[entrypoint] vLLM process exited unexpectedly." >&2
    exit 1
  fi
  sleep 1
done

if [ "$HEALTHY" -ne 1 ]; then
  echo "[entrypoint] ERROR: vLLM failed healthcheck after 240s." >&2
  exit 1
fi

"$@" &
APP_PID=$!
wait "$APP_PID"
