#!/bin/bash

set -e

echo "Starting BRepMAE pre-training..."

# 1: combined_pretrain
# 2: mfinstseg
# 3: cadsynth
# 4: mfcad2
CONFIG_MODE=${CONFIG_MODE:-1}

case $CONFIG_MODE in
    1) DATASET="combined_pretrain" ;;
    2) DATASET="mfinstseg" ;;
    3) DATASET="cadsynth" ;;
    4) DATASET="mfcad2" ;;
    *) echo "Unknown CONFIG_MODE: $CONFIG_MODE"; exit 1 ;;
esac

COMMON_ARGS=(
    --dataset "$DATASET"
    --device 0
    --batch_size 256
    --max_epoch 150
    --lr 1e-4
    --mask_rate 0.8
    --num_workers 16
    --seed 42
    --early_stopping
    --patience 25
)

echo "Dataset: $DATASET"
python brepmae_pre.py "${COMMON_ARGS[@]}"
