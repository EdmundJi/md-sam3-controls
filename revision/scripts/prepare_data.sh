#!/usr/bin/env bash
set -e

# Script to prepare datasets
# Usage: bash scripts/prepare_data.sh

echo "========================================="
echo "Preparing datasets"
echo "========================================="

# Check if raw data exists
if [ ! -d "data/raw" ]; then
    echo "ERROR: data/raw directory not found"
    echo "Please download datasets and place them in data/raw/"
    exit 1
fi

# TODO: Add dataset preprocessing steps
# Examples:
# - Extract compressed files
# - Convert to standard format
# - Split into train/val/test
# - Generate index files

echo ""
echo "Processing raw data..."
# python scripts/process_data.py

echo ""
echo "Dataset preparation complete!"
echo "Output: data/processed/"
