#!/usr/bin/env bash
# =============================================================================
# TurboQuant Perplexity Validation
# Validates that TQ3_0 KV quantization produces zero accuracy loss
# =============================================================================
# Usage: ./03_perplexity.sh [MODEL_PATH] [TEST_FILE] [OUTPUT_DIR]
# =============================================================================

set -e

MODEL="${1:-/mnt/model/Qwen/Qwen3.5-9B-Q8_0.gguf}"
TEST_FILE="${2:-./docs/test_corpus.txt}"
OUTPUT_DIR="${3:-./results}"
PPL="$HOME/llama-turboquant/build/bin/llama-perplexity"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RESULT_FILE="$OUTPUT_DIR/perplexity_${TIMESTAMP}.md"

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Model not found: $MODEL"; exit 1
fi
if [ ! -x "$PPL" ]; then
    echo "ERROR: llama-perplexity not found. Run 01_build.sh first"; exit 1
fi

# If no test file provided, create one
if [ ! -f "$TEST_FILE" ]; then
    echo "Test file not found, using built-in corpus..."
    TEST_FILE="/tmp/tq3_ppl_test.txt"
    cat > "$TEST_FILE" << 'CORPUS'
Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans. AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals. Machine learning, a subfield of AI, is concerned with the development of algorithms and statistical models that enable computers to perform tasks without being explicitly programmed. Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised. Deep-learning architectures such as deep neural networks, recurrent neural networks, convolutional neural networks, and transformers have been applied to fields including computer vision, speech recognition, natural language processing, machine translation, bioinformatics, drug design, medical image analysis, climate science, and board game programs, where they have produced results comparable to and in some cases surpassing human expert performance. Natural language processing (NLP) is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language. Large language models are neural networks with many parameters trained on large quantities of text. The KV cache stores key-value pairs from attention computations, and compressing it reduces memory usage during inference for long contexts. TurboQuant is a compression algorithm that uses polar coordinate quantization and Johnson-Lindenstrauss transforms to achieve 3-bit KV cache compression with zero accuracy loss. The algorithm combines PolarQuant for main compression and QJL for 1-bit residual correction, enabling 6x memory reduction and 8x speedup on long context inference tasks when using dedicated hardware kernels.
CORPUS
fi

echo "====================================================="
echo " TurboQuant Perplexity Validation"
echo " Model : $MODEL"
echo " Corpus: $TEST_FILE"
echo "====================================================="

run_ppl() {
    local label="$1"
    shift
    echo "--- $label ---"
    "$PPL" -m "$MODEL" -f "$TEST_FILE" -ngl 0 -c 256 "$@" 2>&1 \
        | grep -E "perplexity|PPL|[0-9]+\.[0-9]+ \+/-|Final" \
        | tail -5
    echo ""
}

{
echo "# TurboQuant Perplexity Validation"
echo ""
echo "- **Date**: $(date)"
echo "- **Model**: $(basename "$MODEL")"
echo "- **Context**: 256 tokens"
echo "- **Purpose**: Verify TQ3_0 introduces zero accuracy degradation"
echo ""
echo "## Results"
echo ""
echo '```'
run_ppl "Baseline f16 KV (reference)"     -fa 1
run_ppl "TurboQuant TQ3_0 KV"             -ctk tq3_0 -ctv tq3_0 -fa 1
echo '```'
echo ""
echo "## Interpretation"
echo ""
echo "If TQ3_0 PPL ≈ f16 PPL (within ±0.01), accuracy loss is negligible."
echo "This validates the TurboQuant paper claim of zero perplexity degradation."
echo ""
} | tee "$RESULT_FILE"

echo "Results saved to: $RESULT_FILE"
