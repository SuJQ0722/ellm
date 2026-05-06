#!/bin/bash
# LSTM 推理 + 可视化 (使用 uv run)
set -e

PROJECT_ROOT="/mnt/afs_agents/sujiaqi/workspace/frontend"
OUTPUT_DIR="${PROJECT_ROOT}/data/output/lstm"

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo "  LSTM Inference + Visualization"
echo "  Data: vpp_24h15min_data.csv"
echo "  Output: ${OUTPUT_DIR}"
echo "============================================"

uv run python "${PROJECT_ROOT}/predict/inference_and_visualize.py"

echo ""
echo "============================================"
echo "  Done! Results in: ${OUTPUT_DIR}/"
echo "============================================"
