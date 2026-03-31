#!/usr/bin/env bash
# =============================================================================
# TurboQuant Build Script for NVIDIA DGX Spark (GB10 / CUDA 13.0 / aarch64)
# =============================================================================
# 参考: https://github.com/ggml-org/llama.cpp/discussions/20969
# Fork:  https://github.com/Aaryan-Kapoor/llama.cpp/tree/turboquant-tq3_0
# =============================================================================

set -e

INSTALL_DIR="${1:-$HOME/llama-turboquant}"
CUDA_PATH="/usr/local/cuda-13.0"

echo "====================================================="
echo " TurboQuant Build for DGX Spark (GB10 + CUDA 13.0)"
echo "====================================================="
echo "Install dir: $INSTALL_DIR"
echo ""

# ---------------------------------------------------------------------------
# 1. 依赖检查
# ---------------------------------------------------------------------------
echo "[1/4] Checking dependencies..."
command -v git   >/dev/null || { echo "ERROR: git not found"; exit 1; }
command -v cmake >/dev/null || { echo "ERROR: cmake not found"; exit 1; }
"$CUDA_PATH/bin/nvcc" --version >/dev/null 2>&1 || {
    echo "ERROR: nvcc not found at $CUDA_PATH/bin/nvcc"
    echo "       Set CUDA_PATH to your CUDA installation"
    exit 1
}
echo "   OK: git, cmake, nvcc found"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null \
    && echo "" || echo "   WARNING: nvidia-smi not accessible"

# ---------------------------------------------------------------------------
# 2. 克隆 TurboQuant fork
# ---------------------------------------------------------------------------
echo "[2/4] Cloning Aaryan-Kapoor/llama.cpp (turboquant-tq3_0 branch)..."
if [ -d "$INSTALL_DIR" ]; then
    echo "   Directory exists, pulling latest..."
    cd "$INSTALL_DIR" && git pull
else
    git clone --depth=1 \
        --branch turboquant-tq3_0 \
        https://github.com/Aaryan-Kapoor/llama.cpp \
        "$INSTALL_DIR"
fi
cd "$INSTALL_DIR"
echo "   Commit: $(git log --oneline -1)"

# ---------------------------------------------------------------------------
# 3. CMake 配置（启用 CUDA / Blackwell GB10 sm_121a）
# ---------------------------------------------------------------------------
echo "[3/4] Configuring CMake with CUDA backend..."
export PATH="$PATH:$CUDA_PATH/bin"
export CUDACXX="$CUDA_PATH/bin/nvcc"

cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc"

# ---------------------------------------------------------------------------
# 4. 编译（主要二进制文件）
# ---------------------------------------------------------------------------
echo "[4/4] Building (this takes ~10 minutes on 20 cores)..."
cmake --build build \
    --config Release \
    -j"$(nproc)" \
    --target llama-bench llama-cli llama-perplexity llama-server

echo ""
echo "====================================================="
echo " Build complete!"
echo " Binaries: $INSTALL_DIR/build/bin/"
echo "====================================================="
ls -lh "$INSTALL_DIR/build/bin/llama-bench" \
       "$INSTALL_DIR/build/bin/llama-cli" \
       "$INSTALL_DIR/build/bin/llama-perplexity"
echo ""
echo "New KV cache type added: tq3_0 (TurboQuant 3-bit)"
echo "  Use with: -ctk tq3_0 -ctv tq3_0 -fa 1"
