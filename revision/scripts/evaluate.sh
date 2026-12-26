#!/usr/bin/env bash
set -e

# Evaluation script
# Usage: bash scripts/evaluate.sh <output_dir>

OUTPUT_DIR="${1:-.}"

echo "========================================="
echo "Evaluating Results"
echo "========================================="
echo "Output directory: $OUTPUT_DIR"
echo ""

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "ERROR: Output directory not found: $OUTPUT_DIR"
    exit 1
fi

python -m src.evaluation.evaluate \
  --output-dir "$OUTPUT_DIR" \
  --save-metrics

echo ""
echo "========================================="
echo "Evaluation completed"
echo "========================================="
