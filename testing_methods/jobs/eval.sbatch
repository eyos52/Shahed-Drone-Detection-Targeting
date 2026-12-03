#!/usr/bin/env bash
#SBATCH --job-name=shahed-eval
#SBATCH --partition=gpu-dev
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/scratch/client/users/muxing/%x-%j.out
set -euo pipefail
export YOLO_CONFIG_DIR=/lustre/scratch/client/users/muxing/.ultra
/lustre/scratch/client/users/muxing/evalenv/bin/python -u \
  /lustre/scratch/client/users/muxing/testset/evaluate.py
