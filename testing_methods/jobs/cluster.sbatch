#!/usr/bin/env bash
#SBATCH --job-name=shahed-cluster
#SBATCH --partition=htc
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/lustre/scratch/client/users/muxing/%x-%j.out
set -euo pipefail
/lustre/scratch/client/users/muxing/pvenv/bin/python /lustre/scratch/client/users/muxing/pipeline/scripts/shahed_pipeline/cluster_images.py --pool /lustre/scratch/client/users/muxing/shahed_pool --out /lustre/scratch/client/users/muxing/shahed_cluster --hamming 6 --one-per-stem
