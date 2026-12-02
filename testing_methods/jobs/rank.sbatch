#!/usr/bin/env bash
#SBATCH --job-name=shahed-rank
#SBATCH --partition=htc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/scratch/client/users/muxing/%x-%j.out
set -euo pipefail
/lustre/scratch/client/users/muxing/pvenv/bin/python /lustre/scratch/client/users/muxing/pipeline/scripts/shahed_pipeline/rank_review.py \
  --pool /lustre/scratch/client/users/muxing/shahed_pool --scores /lustre/scratch/client/users/muxing/scores --out /lustre/scratch/client/users/muxing/review \
  --class-map /lustre/scratch/client/users/muxing/pipeline/scripts/shahed_pipeline/class_map.json \
  --reject-sheets 100
