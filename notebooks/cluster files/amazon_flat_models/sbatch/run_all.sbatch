#!/bin/bash
#SBATCH --job-name=flat_pipeline_all
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/run_all.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_flat_models/logs/run_all.err
#SBATCH --partition=cpu-high
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --chdir=/home/infres/nnaranjo-25/churn_project/amazon_flat_models

echo "=== FULL PIPELINE STARTED ==="
echo "Hostname: $(hostname)"
echo "Working directory: $(pwd)"
echo "Date: $(date)"

# Load conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

echo "Environment: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"

# ======================================================
# STEP 1: PREPROCESS
# ======================================================
echo "=== STEP 1: PREPROCESS ==="
python src/preprocess_amazon.py

if [ $? -ne 0 ]; then
    echo "[ERROR] preprocess failed"
    exit 1
fi

# ======================================================
# STEP 2: ITEM CHURN
# ======================================================
echo "=== STEP 2: ITEM CHURN ==="
python src/train_item_churn.py

if [ $? -ne 0 ]; then
    echo "[ERROR] item churn failed"
    exit 1
fi

# ======================================================
# STEP 3: USER CHURN
# ======================================================
echo "=== STEP 3: USER CHURN ==="
python src/train_user_churn.py

if [ $? -ne 0 ]; then
    echo "[ERROR] user churn failed"
    exit 1
fi

echo "=== FULL PIPELINE FINISHED SUCCESSFULLY ==="
date
