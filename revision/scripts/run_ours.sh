#!/usr/bin/env bash
set -e

# Our method experiment runner
# Usage: bash scripts/run_ours.sh configs/ours.yaml

CONFIG="${1:-configs/ours.yaml}"

echo "========================================="
echo "Running Memory-Decoupled SAM3 Experiment"
echo "========================================="
echo "Config: $CONFIG"
echo "Start time: $(date)"
echo ""

python -m src.train \
  --config "$CONFIG" \
  --log-dir "outputs/ours_$(date +%Y%m%d_%H%M%S)"

echo ""
echo "========================================="
echo "Experiment completed"
echo "End time: $(date)"
echo "========================================="
