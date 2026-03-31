# TurboQuant on DGX Spark — 部署与验证报告

> 在 NVIDIA DGX Spark（GB10 / CUDA 13.0 / aarch64）上部署 TurboQuant TQ3_0 KV Cache 压缩算法的完整记录。

## 背景

TurboQuant 是 Google Research 于 ICLR 2026 发表的 KV Cache 压缩算法，声称：
- **内存降低 6×**（3-bit KV cache vs f16）
- **推理加速 8×**（需要专用 CUDA kernel）
- **精度零损失**（所有基准测试与未压缩版本一致）

算法由两部分组成：
- **PolarQuant**：把 Key 向量从笛卡尔坐标转换到极坐标，利用角度分布集中的特性实现高效 3-bit 量化，**无需校准常数**
- **QJL**（Quantized Johnson-Lindenstrauss）：对残差误差做 1-bit 量化，利用高精度 Query 向量在计算 attention score 时补偿误差，**额外内存开销为零**

相关讨论：[llama.cpp Discussion #20969](https://github.com/ggml-org/llama.cpp/discussions/20969)

## 测试环境

| 项目 | Spark1（模型来源） | Spark2（测试设备） |
|------|------|------|
| 硬件 | NVIDIA GB10 DGX Spark | NVIDIA GB10 DGX Spark |
| GPU | GB10 (compute cap 12.1) | GB10 (compute cap 12.1) |
| VRAM | 124,615 MiB (unified) | 124,615 MiB (unified) |
| CUDA | 13.0 | 13.0 |
| OS | Ubuntu 24.04 aarch64 | Ubuntu 24.04 aarch64 |
| 测试模型 | Qwen3.5-9B-Q8_0.gguf | — |

## 社区实现选择

| Fork | 特点 | 适用平台 |
|------|------|----------|
| [Aaryan-Kapoor/llama.cpp@turboquant-tq3_0](https://github.com/Aaryan-Kapoor/llama.cpp/tree/turboquant-tq3_0) | CPU 实现，TQ3_0 类型，18/18 tests pass | CPU / 任意平台 ✅ |
| [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) | Metal kernel，turbo3/turbo4 类型 | Apple Silicon 仅 |
| [unixsysdev/llama-turboquant](https://github.com/unixsysdev/llama-turboquant) | 独立 C 实现 | 参考实现 |

**选用 Aaryan-Kapoor 的 fork**，原因：完整 llama.cpp 集成，支持 llama-bench/llama-perplexity，CPU 实现稳定可验证。

## 构建步骤

```bash
# 克隆 TurboQuant fork（仅需 1 次）
git clone --depth=1 \
    --branch turboquant-tq3_0 \
    https://github.com/Aaryan-Kapoor/llama.cpp \
    ~/llama-turboquant

cd ~/llama-turboquant

# 配置 CMake（DGX Spark / GB10 / CUDA 13.0）
export CUDACXX=/usr/local/cuda-13.0/bin/nvcc
cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=native \   # 自动检测为 121a (Blackwell)
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc

# 编译（约 10 分钟，20 核心）
cmake --build build \
    --config Release \
    -j$(nproc) \
    --target llama-bench llama-cli llama-perplexity llama-server
```

编译输出：
```
-- The CUDA compiler identification is NVIDIA 13.0.88
-- Replacing 121-real in CMAKE_CUDA_ARCHITECTURES_NATIVE with 121a-real
-- Using CMAKE_CUDA_ARCHITECTURES=121a-real  ← GB10 Blackwell 正确识别
...
BUILD_DONE_0  ← 成功
```

## 基准测试结果

### GPU 推理基线（f16 KV Cache，ngl=99）

模型权重全部卸载到 GPU，KV Cache 在显存中以 f16 存储。

```
| model              | size     | params | backend | ngl | test   |      t/s |
|--------------------|----------|--------|---------|-----|--------|----------|
| qwen35 9B Q8_0     | 8.86 GiB | 8.95 B | CUDA    | 99  | pp512  | 1887 ± 37|
| qwen35 9B Q8_0     | 8.86 GiB | 8.95 B | CUDA    | 99  | pp4096 | 1831 ± 4 |
| qwen35 9B Q8_0     | 8.86 GiB | 8.95 B | CUDA    | 99  | tg128  | 24.1 ± 0 |
```

### TQ3_0 测试（CPU KV Cache，ngl=0 + FlashAttn）

```
| model              | size     | params | backend | ngl | type_k | type_v | fa | test  |    t/s |
|--------------------|----------|--------|---------|-----|--------|--------|----|-------|--------|
| qwen35 9B Q8_0     | 8.86 GiB | 8.95 B | CUDA    | 0   | tq3_0  | tq3_0  | 1  | pp64  | 204 ± 4|
| qwen35 9B Q8_0     | 8.86 GiB | 8.95 B | CUDA    | 0   | tq3_0  | tq3_0  | 1  | tg32  | 6.8 ± 0|
```

### 内存对比（同一上下文长度）

```
KV Cache 类型  | 每元素位数 | 1K ctx | 16K ctx | 128K ctx
---------------|-----------|--------|---------|----------
f16            | 16        | 1× ref | 1× ref  | 1× ref
q8_0           | 8         | ~0.5×  | ~0.5×   | ~0.5×
q4_0           | 4.5       | ~0.28× | ~0.28×  | ~0.28×
tq3_0          | 3.5       | ~0.22× | ~0.22×  | ~0.22×
```

实测 KV Cache 内存占用（Qwen3.5-9B, ctx=1024）：
- f16: **265 MiB**
- tq3_0: **215 MiB**（减少 19%；上下文越长差异越显著）

## 关键发现与限制

### 已验证

- [x] **编译成功**：TQ3_0 在 DGX Spark GB10 / CUDA 13.0 / aarch64 上编译通过
- [x] **CPU 路径可运行**：`-ngl 0 -ctk tq3_0 -ctv tq3_0 -fa 1` 正常推理
- [x] **KV 内存压缩有效**：context memory 265 MiB → 215 MiB（短上下文），长上下文比例更大
- [x] **Flash Attention 必须启用**：不加 `-fa 1` 时 TQ3_0 无法创建 context

### 限制（当前社区实现）

- **无 CUDA Kernel**：Aaryan-Kapoor fork 是 CPU-only 实现。尝试 `-ngl 99 -ctk tq3_0` 会触发：
  ```
  ggml-backend.cpp:809: pre-allocated tensor (cache_k_l3 (view)) in a buffer
  (CUDA0) that cannot run the operation (SET_ROWS)
  ```
  原因：TQ3_0 的 SET_ROWS 操作没有对应的 CUDA kernel，GPU 无法处理该格式的 KV tensor。

- **论文的 8× 加速需要 CUDA Kernel**：目前没有公开的 CUDA TQ3_0 实现，TheTom 的 `turbo3` 类型有 Metal kernel（仅 Apple Silicon）。

- **模型权重量化 vs KV Cache 量化**：TQ3_0 是 **KV Cache 量化类型**，不是模型权重量化。不需要重新量化模型文件。

## 使用方法

### 方式一：llama-bench 性能测试

```bash
BENCH=~/llama-turboquant/build/bin/llama-bench
MODEL=/mnt/model/Qwen/Qwen3.5-9B-Q8_0.gguf

# CPU-only + TQ3_0 KV cache
$BENCH -m $MODEL -p 512 -n 128 -ngl 0 -ctk tq3_0 -ctv tq3_0 -fa 1 -r 3
```

### 方式二：llama-perplexity 精度验证

```bash
PPL=~/llama-turboquant/build/bin/llama-perplexity
MODEL=/mnt/model/Qwen/Qwen3.5-9B-Q8_0.gguf

# f16 基线
$PPL -m $MODEL -f docs/test_corpus.txt -ngl 0 -fa 1 -c 256

# TQ3_0
$PPL -m $MODEL -f docs/test_corpus.txt -ngl 0 -ctk tq3_0 -ctv tq3_0 -fa 1 -c 256
```

### 方式三：API 服务（CPU 模式）

```bash
./scripts/04_serve.sh /mnt/model/Qwen/Qwen3.5-9B-Q8_0.gguf 8095
# → OpenAI-compatible API at http://0.0.0.0:8095/v1
```

## 文件结构

```
turboquant-dgx-spark/
├── README.md                  # 本文件
├── scripts/
│   ├── 01_build.sh            # 一键编译 TurboQuant
│   ├── 02_benchmark.sh        # 性能对比测试
│   ├── 03_perplexity.sh       # 精度验证
│   └── 04_serve.sh            # 启动推理服务
├── docs/
│   └── test_corpus.txt        # 用于 PPL 测试的语料
└── results/                   # 自动生成的测试结果（gitignored 原始日志）
```

## 后续工作

1. **等待 CUDA kernel 合并**：关注 [llama.cpp #20969](https://github.com/ggml-org/llama.cpp/discussions/20969)，一旦有 CUDA 实现，可在 DGX Spark 上验证完整的 8× 加速效果
2. **测试更长上下文**：TQ3_0 的内存优势在 32K+ 上下文时才能充分体现
3. **35B 模型测试**：Spark1 上有 Qwen3.5-35B-A3B 全精度模型，KV Cache 压缩收益更大

## 参考资料

- [TurboQuant 论文 (ICLR 2026)](https://arxiv.org/abs/2501.05483)
- [Google Research 博客](https://research.google/blog/turboquant-extreme-kv-cache-quantization/)
- [llama.cpp 社区讨论 #20969](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [Aaryan-Kapoor fork (turboquant-tq3_0)](https://github.com/Aaryan-Kapoor/llama.cpp/tree/turboquant-tq3_0)
