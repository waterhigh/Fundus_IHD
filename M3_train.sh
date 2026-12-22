#!/bin/bash
export CUDA_VISIBLE_DEVICES=5
# ==============================================================================
# Bash script: Run train.py in background using nohup
#
# Features:
#   - Start training with configurable parameters
#   - Automatically generate unique log file and output directory based on parameters and timestamp
#   - Run process in background and print PID to console
#   - Provide monitoring and termination instructions
# ==============================================================================

# --- 1. User Configuration Area ---

# Descriptive name for the experiment
RUN_NAME="3M_model_full_sized_gated_IDNet_smoke012_drink012"

# Training hyperparameters
EPOCHS=50
BATCH_SIZE=4
LEARNING_RATE=1e-5
# /home/eyeuser/link2zhihuieye/RETFound_MAE/ICD_MIL/M3/ablation
# Data paths (replace with your actual paths)
TRAIN_DATA_PATH="/home/eyeuser/link2zhihuieye/RETFound_MAE/ICD_MIL/dataset/train_smoke_drink.xlsx"
VAL_DATA_PATH="/home/eyeuser/link2zhihuieye/RETFound_MAE/ICD_MIL/dataset/val_smoke_drink.xlsx"


# --- 2. Auto-generate Names and Paths ---

# Get current timestamp in format: YYYYMMDD_HHMMSS
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Combine into unique experiment ID for naming
# Format: RUN_NAME_lr<lr>_bs<bs>_ep<epochs>_<timestamp>
EXPERIMENT_ID="${RUN_NAME}_lr${LEARNING_RATE}_bs${BATCH_SIZE}_ep${EPOCHS}_${TIMESTAMP}"

# Define output directory and log file paths
OUTPUT_DIR="./3M_results/${EXPERIMENT_ID}"
LOG_FILE="./3M_logs/${EXPERIMENT_ID}.log"

# Create logs directory if it doesn't exist
mkdir -p ./3M_logs
mkdir -p ./3M_results

# --- 3. Execute Training Command ---

echo "=========================================================="
echo "Preparing to start training task..."
echo "  - Experiment ID: ${EXPERIMENT_ID}"
echo "  - Output directory: ${OUTPUT_DIR}"
echo "  - Log file: ${LOG_FILE}"
echo "=========================================================="

# Use nohup to run python script in background
# > ${LOG_FILE}: Redirect stdout to log file
# 2>&1: Redirect stderr to stdout (log everything)
# &: Run command in background
nohup python M3_train.py \
    --train-data-path "${TRAIN_DATA_PATH}" \
    --val-data-path "${VAL_DATA_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH_SIZE} \
    --lr ${LEARNING_RATE} > ${LOG_FILE} 2>&1 &

# Capture PID of the background process
PID=$!


# --- 4. Display Task Information ---

echo "Training started in background!"
echo ""
echo "  Process PID: ${PID}"
echo ""
echo "  You can monitor the log with:"
echo "  tail -f ${LOG_FILE}"
echo ""
echo "  To stop training, use:"
echo "  kill ${PID}"
echo "=========================================================="
