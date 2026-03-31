#!/usr/bin/env bash
# =============================================================================
# TurboQuant Benchmark Script
# Compares f16 KV cache baseline vs TQ3_0 KV cache
# =============================================================================
# Usage: ./02_benchmark.sh [MODEL_PATH] [OUTPUT_DIR]
# =============================================================================

set -e

MODEL="${1:-/mnt/model/Qwen/Qwen3.5-9B-Q8_0.gguf}"
OUTPUT_DIR="${2:-./results}"
BENCH="$HOME/llama-turboquant/build/bin/llama-bench"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RESULT_FILE="$OUTPUT_DIR/bench_${TIMESTAMP}.md"

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Model not found: $MODEL"
    echo "Usage: $0 [model_path] [output_dir]"
    exit 1
fi

if [ ! -x "$BENCH" ]; then
    echo "ERROR: llama-bench not found at $BENCH"
    echo "Run 01_build.sh first"
    exit 1
fi

echo "====================================================="
echo " TurboQuant Benchmark"
echo " Model : $MODEL"
echo " Output: $RESULT_FILE"
echo "====================================================="

{
echo "# TurboQuant Benchmark Results"
echo ""
echo "- **Date**: $(date)"
echo "- **Model**: $(basename "$MODEL")"
echo "- **Device**: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU only')"
echo "- **CUDA**: $(nvcc --version 2>/dev/null | grep release | awk '{print $6}' || echo 'N/A')"
echo "- **Arch**: $(uname -m)"
echo ""

# ------------------------------------------------------------------
# Test A: GPU offload (ngl=99), f16 KV — production-like baseline
# ------------------------------------------------------------------
echo "## Test A: GPU-offloaded Model, f16 KV Cache (Production Baseline)"
echo ""
echo '```'
"$BENCH" -m "$MODEL" \
    -p 512,4096 \
    -n 128 \
    -ngl 99 \
    -r 3 2>&1
echo '```'
echo ""

# ------------------------------------------------------------------
# Test B: CPU-only, f16 KV + FlashAttn
# ------------------------------------------------------------------
echo "## Test B: CPU-only, f16 KV Cache + Flash Attention"
echo ""
echo '```'
"$BENCH" -m "$MODEL" \
    -p 128,512 \
    -n 64 \
    -ngl 0 \
    -fa 1 \
    -r 3 2>&1
echo '```'
echo ""

# ------------------------------------------------------------------
# Test C: CPU-only, TQ3_0 KV + FlashAttn  ← TurboQuant
# NOTE: TQ3_0 requires -fa 1 (Flash Attention) and CPU KV cache
#       GPU kernels for TQ3_0 are not yet implemented upstream
# ------------------------------------------------------------------
echo "## Test C: CPU-only, TQ3_0 KV Cache + Flash Attention (TurboQuant)"
echo ""
echo '```'
"$BENCH" -m "$MODEL" \
    -p 128,512 \
    -n 64 \
    -ngl 0 \
    -ctk tq3_0 \
    -ctv tq3_0 \
    -fa 1 \
    -r 3 2>&1
echo '```'
echo ""

# ------------------------------------------------------------------
# Memory comparison (theoretical)
# ------------------------------------------------------------------
echo "## Memory Comparison (Theoretical KV Cache Size)"
echo ""
echo "| KV Type  | Bits/element | 1K ctx | 16K ctx | 128K ctx |"
echo "|----------|:------------:|-------:|--------:|---------:|"
echo "| f16      | 16           | 1× ref | 1× ref  | 1× ref   |"
echo "| q8_0     | 8            | ~0.5×  | ~0.5×   | ~0.5×    |"
echo "| q4_0     | 4.5          | ~0.28× | ~0.28×  | ~0.28×   |"
echo "| **tq3_0**| **3.5**      | **~0.22×** | **~0.22×** | **~0.22×** |"
echo ""
echo "> TQ3_0 = PolarQuant (polar coordinate quantization) + QJL (1-bit residual)"
echo "> Reference: TurboQuant paper, ICLR 2026"
echo ""

} | tee "$RESULT_FILE"

echo ""
echo "Results saved to: $RESULT_FILE"
