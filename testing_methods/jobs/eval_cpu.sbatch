#!/usr/bin/env bash
#SBATCH --job-name=shahed-eval-cpu
#SBATCH --partition=htc
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/lustre/scratch/client/users/muxing/%x-%j.out
set -euo pipefail
export YOLO_CONFIG_DIR=/lustre/scratch/client/users/muxing/.ultra
export OMP_NUM_THREADS=24
/lustre/scratch/client/users/muxing/evalenv/bin/python -u \
  /lustre/scratch/client/users/muxing/testset/evaluate.py
