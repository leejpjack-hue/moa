#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-Lite (IQ2_XXS GGUF) via llama.cpp for use as MOA_DRIVER.
# Expects model weights under MODEL_DIR (default: ~/models/qwen4-lite) and
# llama-server at LLAMA_BIN (default: ~/llama-bin/llama-b13005/llama-server).
set -euo pipefail

MODEL_DIR="${1:-${MODEL_DIR:-$HOME/models/qwen4-lite}}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/llama-bin/llama-b13005/llama-server}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"
HOST="${HOST:-127.0.0.1}"

MAIN_GGUF="$MODEL_DIR/Qwen4-35B-A3B-UD-IQ2_XXS-REAP224-Engram-Q2_0.gguf"
ADAPTER_GGUF="$MODEL_DIR/sidecars/Qwen4-35B-A3B-REAP224-AntiLoop.gguf"

if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "llama-server not found at $LLAMA_BIN" >&2
  echo "Install: curl -fL -o /tmp/llama.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13005/llama-b13005-bin-ubuntu-x64.tar.gz && mkdir -p \$HOME/llama-bin && tar -xzf /tmp/llama.tar.gz -C \$HOME/llama-bin" >&2
  exit 1
fi
if [[ ! -f "$MAIN_GGUF" ]]; then
  echo "Missing $MAIN_GGUF" >&2
  echo "Download from HF: huggingface-cli download Poindexter-Labs/Qwen4-35B-A3B-Lite --local-dir $MODEL_DIR" >&2
  exit 1
fi

LIB_DIR="$(cd "$(dirname "$LLAMA_BIN")" && pwd)"
export LD_LIBRARY_PATH="$LIB_DIR:${LD_LIBRARY_PATH:-}"

LORA_ARGS=()
if [[ -f "$ADAPTER_GGUF" ]]; then
  LORA_ARGS=(--lora-scaled "$ADAPTER_GGUF:1")
fi

echo "Starting llama-server on http://${HOST}:${PORT} (CTX=${CTX}, CPU-only)"
exec "$LLAMA_BIN" \
  -m "$MAIN_GGUF" \
  "${LORA_ARGS[@]}" \
  --alias Qwen4-35B-A3B-Lite \
  --host "$HOST" --port "$PORT" \
  -c "$CTX" -ctk q8_0 -ctv q8_0 \
  -np 1 -ngl 0 -t "$(nproc)" \
  -fa on --jinja --reasoning on \
  --load-mode mmap --lazy-mode auto \
  --spec-type none
