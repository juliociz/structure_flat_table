#!/bin/bash
#SBATCH --job-name=user_churn
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/user_churn_%j.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/user_churn_%j.err
#SBATCH --partition=cpu-high
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

echo "=== USER CHURN JOB STARTED ==="
echo "Hostname: $(hostname)"
echo "Date: $(date)"

# Load conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

echo "Environment: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"

# Move to project folder
cd ~/churn_project/amazon_flat_models
echo "Working dir: $(pwd)"

# IMPORTANT: unbuffered mode
python -u src/train_user_churn.py

echo "=== JOB FINISHED ==="
date
