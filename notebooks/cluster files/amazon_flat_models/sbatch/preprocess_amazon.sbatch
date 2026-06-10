#!/bin/bash
#SBATCH --job-name=preprocess_amazon
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/preprocess_amazon.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/preprocess_amazon.err
#SBATCH --partition=cpu-high
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1:00:00

echo "=== SBATCH STARTED ==="
echo "Hostname: $(hostname)"
echo "Date: $(date)"

# Load conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

echo "Environment: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"

#  MOVE TO YOUR PIPELINE FOLDER
cd ~/churn_project/amazon_flat_models
echo "Working dir: $(pwd)"

#  RUN SCRIPT FROM src
python -u src/preprocess_amazon.py

echo "=== SCRIPT FINISHED ==="
date
