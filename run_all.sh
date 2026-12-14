#!/usr/bin/env bash
set -e
mkdir -p logs
GPU_ID="${1:-0}"
echo "Launching WaveMedCLIPSeg Decoupled 6-Row Ablation on GPU $GPU_ID in background..."
CUDA_VISIBLE_DEVICES="$GPU_ID" WAVEMED_DATA_DIR="./data" WAVEMED_OUT_DIR="./outputs/prl_ablation" WAVEMED_RUN_DIR="./outputs/runs" WAVEMED_REPO_DIR="./MedCLIPSeg" WAVEMEDCLIPSEG_NUM_WORKERS=4 \
    nohup python3 -u wavemedclipseg_prl_server.py > logs/ablation.log 2>&1 &
PID=$!
echo "Started PID $PID! Monitor live with:"
echo "  tail -f logs/ablation.log"
