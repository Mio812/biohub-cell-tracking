#!/usr/bin/env bash
# Third seed of the stack's UNet + node-transformer, exact public recipe (alltrain, lr 1e-4, batch 8,
# downsample 1,4,4, window 2, pool 5 um, det weights 1.0 / 0.01, brightness+flip), seed 271828.
# Restarts from checkpoint_last.pth on any crash. ~50 min/epoch on the RTX 5070 Ti.
cd /d/kaggle/Biohub/work/train_bench || exit 1
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 BIOHUB_DATA_DIR=/d/kaggle/Biohub/data/train
export PYTHONPATH=/d/kaggle/Biohub/work/pub/seed314159/repo/src:/d/kaggle/Biohub/work/pub/seed314159/repo/scripts
export SEED3_SNAPSHOT_EVERY=10
for attempt in $(seq 1 20); do
  echo "$(date -u +%F\ %T) start attempt $attempt"
  ../../.venv/Scripts/python.exe train_seed3.py --method unet_transformer_alltrain_seed271828_v1 \
    --data-dir /d/kaggle/Biohub/data/train --splits splits_alltrain.json --split 0 --epochs 500 \
    --batch-size 8 --num-workers 4 --single-gpu --downsample 1,4,4 --window-size 2 --pool-kernel-um 5.0 \
    --det-loss-weight 1.0 --det-neg-weight 0.01 --lr 1e-4 --seed 271828 && break
  echo "$(date -u +%F\ %T) trainer exited with $?; restarting in 60 s"; sleep 60
done
