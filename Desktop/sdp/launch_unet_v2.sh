#!/bin/bash
# Launch UNet V2 Retraining with caffeinate (prevent sleep)
# Usage: bash launch_unet_v2.sh

set -e

echo "=========================================="
echo "  UNet V2 RETRAINING LAUNCHER"
echo "=========================================="

# Get absolute paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
SCRIPT="${SCRIPT_DIR}/train_unet_v2.py"

if [ ! -f "$PYTHON_BIN" ]; then
    echo "[ERROR] Python executable not found: $PYTHON_BIN"
    exit 1
fi

if [ ! -f "$SCRIPT" ]; then
    echo "[ERROR] Training script not found: $SCRIPT"
    exit 1
fi

echo "  Python: $PYTHON_BIN"
echo "  Script: $SCRIPT"
echo "  Output: train_unet_v2_log.txt"
echo ""

# Run with caffeinate to prevent sleep
echo "Starting training (caffeinate enabled)..."
caffeinate -i "$PYTHON_BIN" -u "$SCRIPT" \
    --epochs 100 \
    --batch_size 2 \
    --lr 2e-4 \
    --accum_steps 4 \
    --cfg_dropout 0.15

echo ""
echo "=========================================="
echo "  Training complete!"
echo "=========================================="
