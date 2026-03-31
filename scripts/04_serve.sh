#!/usr/bin/env bash
# =============================================================================
# TurboQuant llama-server — OpenAI-compatible API with TQ3_0 KV cache
# =============================================================================
# Usage: ./04_serve.sh [MODEL_PATH] [PORT]
# =============================================================================

MODEL="${1:-/mnt/model/Qwen/Qwen3.5-9B-Q8_0.gguf}"
PORT="${2:-8095}"
SERVER="$HOME/llama-turboquant/build/bin/llama-server"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Model not found: $MODEL"; exit 1
fi

echo "====================================================="
echo " Starting llama-server with TQ3_0 KV cache"
echo " Model : $MODEL"
echo " Port  : $PORT"
echo " API   : http://0.0.0.0:$PORT/v1"
echo "====================================================="
echo ""
echo "NOTE: TQ3_0 requires -nkvo (KV on CPU) + -fa (Flash Attention)"
echo "      Model weights are still GPU-accelerated with -ngl 99"
echo "      GPU kernel support for TQ3_0 is pending upstream merge"
echo ""

exec "$SERVER" \
    --model "$MODEL" \
    --port "$PORT" \
    --host 0.0.0.0 \
    --ctx-size 32768 \
    --n-gpu-layers 0 \
    --cache-type-k tq3_0 \
    --cache-type-v tq3_0 \
    --flash-attn \
    --threads "$(nproc)" \
    --log-disable
