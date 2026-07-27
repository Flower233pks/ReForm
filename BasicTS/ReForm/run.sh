#!/bin/bash
set -euo pipefail

# Usage example:
# nohup bash ReForm/run.sh SMART-DS-SFO3 6,7 > logs/reform_pipeline_SFO3.out 2>&1 &

REGION=${1:-}
GPUS=${2:-"0,1,2,3,4,5,6,7"}

if [ -z "$REGION" ]; then
    echo "Error: Please provide a region name."
    echo "Usage example: bash ReForm/run.sh SMART-DS-SFO3 0,1,2,3"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

echo "Project root: $PROJECT_ROOT"
echo "Training region: $REGION | GPUs: $GPUS"
echo "--------------------------------------------------------"

# =====================================================================
# 1. Run Stage 1
# =====================================================================

echo "[1/2] Starting Stage 1: training the WeatherForm backbone for $REGION..."

STAGE1_CONFIG="ReForm/${REGION}-WeekToDay-Stage1.py"
STAGE2_CONFIG="ReForm/${REGION}-WeekToDay-Stage2.py"

echo "Stage 1 config: $STAGE1_CONFIG"
echo "Stage 2 config: $STAGE2_CONFIG"

if [ ! -f "$STAGE1_CONFIG" ]; then
    echo "Error: Stage 1 config file not found: $STAGE1_CONFIG"
    exit 1
fi

if [ ! -f "$STAGE2_CONFIG" ]; then
    echo "Error: Stage 2 config file not found: $STAGE2_CONFIG"
    exit 1
fi

python experiments/train.py -c "$STAGE1_CONFIG" --gpus "$GPUS"

echo "Stage 1 training completed successfully."
echo "--------------------------------------------------------"

# =====================================================================
# 2. Locate the best Stage 1 checkpoint
# =====================================================================

echo "Searching for the best Stage 1 checkpoint..."

LATEST_CKPT="$(
    find checkpoints/WeatherForm \
        -path "*/WeekToDay_${REGION}_*/*/*_best_val_*.pt" \
        -type f \
        -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
)"

if [ -z "$LATEST_CKPT" ]; then
    echo "Error: Could not find a Stage 1 checkpoint for region $REGION."
    echo "Please check whether Stage 1 training completed successfully."
    echo "Search pattern: checkpoints/WeatherForm/WeekToDay_${REGION}_*/*/*_best_val_*.pt"
    exit 1
fi

echo "Found best Stage 1 checkpoint: $LATEST_CKPT"
echo "--------------------------------------------------------"

# =====================================================================
# 3. Pass the checkpoint path to Stage 2 and run Stage 2
# =====================================================================

echo "[2/2] Starting Stage 2: training the calendar-routed refinement module..."

export STAGE1_CKPT_PATH="$PROJECT_ROOT/$LATEST_CKPT"

echo "STAGE1_CKPT_PATH=$STAGE1_CKPT_PATH"

python experiments/train.py -c "$STAGE2_CONFIG" --gpus "$GPUS"

echo "Two-stage ReForm pipeline completed successfully for region $REGION."
