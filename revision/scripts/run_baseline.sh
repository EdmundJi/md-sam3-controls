#!/usr/bin/env bash
set -e

# Baseline experiment runner
# Usage: bash scripts/run_baseline.sh configs/baseline.yaml

CONFIG="${1:-configs/baseline.yaml}"

echo "========================================="
echo "Running Baseline Experiment"
echo "========================================="
echo "Config: $CONFIG"
echo "Start time: $(date)"
echo ""

python -m src.train \
  --config "$CONFIG" \
  --log-dir "outputs/baseline_$(date +%Y%m%d_%H%M%S)"

echo ""
echo "========================================="
echo "Baseline experiment completed"
echo "End time: $(date)"
echo "========================================="
