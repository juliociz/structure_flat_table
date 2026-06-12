#!/bin/bash
#SBATCH --job-name=preprocess_amazon
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/preprocess_amazon_%j.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/preprocess_amazon_%j.err
#SBATCH --partition=cpu-high
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1:00:00

echo "=== SBATCH STARTED ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Date: $(date)"

# ============================================================
# LOAD CONDA
# ============================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

echo "Environment: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"

# ============================================================
# MOVE TO PROJECT
# ============================================================

cd ~/churn_project/amazon_flat_models
echo "Working dir: $(pwd)"

# ✅ DEBUG: CHECK FILE EXISTS
echo "Listing src:"
ls -lh src/

# ============================================================
# RUN SCRIPT
# ============================================================

echo "Running preprocess..."

python -u src/preprocess_amazon.py

EXIT_CODE=$?
echo "Python exit code: $EXIT_CODE"

# ============================================================
# FINISH
# ============================================================

echo "=== SCRIPT FINISHED ==="
date
