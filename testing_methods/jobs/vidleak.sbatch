#!/usr/bin/env bash
#SBATCH --job-name=shahed-vidleak
#SBATCH --partition=htc
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/scratch/client/users/muxing/%x-%j.out
set -euo pipefail
/lustre/scratch/client/users/muxing/pvenv/bin/python -u \
  /lustre/scratch/client/users/muxing/vidleak/vidleak.py
