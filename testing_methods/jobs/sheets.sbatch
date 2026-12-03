#!/usr/bin/env bash
#SBATCH --job-name=shahed-sheets
#SBATCH --partition=htc
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/scratch/client/users/muxing/%x-%j.out
set -euo pipefail
P=/lustre/scratch/client/users/muxing/pipeline/scripts/shahed_pipeline/contact_sheets.py
/lustre/scratch/client/users/muxing/pvenv/bin/python $P --pool /lustre/scratch/client/users/muxing/shahed_pool --cluster /lustre/scratch/client/users/muxing/shahed_cluster --out /lustre/scratch/client/users/muxing/sheets/reps --mode reps --per-cluster 3
/lustre/scratch/client/users/muxing/pvenv/bin/python $P --pool /lustre/scratch/client/users/muxing/shahed_pool --cluster /lustre/scratch/client/users/muxing/shahed_cluster --out /lustre/scratch/client/users/muxing/sheets/singles --mode singletons --max-size 2
