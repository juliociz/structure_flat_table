#!/bin/bash
#SBATCH --job-name=hgat
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/hgat_%j.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/hgat_%j.err

echo "=== JOB START ==="
date
echo "Hostname: $(hostname)"

# Load conda properly (KEEP pyg)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyg

echo "Python: $(which python)"
python --version

# GPU info
echo "=== GPU INFO ==="
nvidia-smi

cd ~/churn_project

echo "=== HGAT USER ==="
python -u amazon_gnn_models/src/train_hgat_user_churn.py

echo "=== HGAT ITEM ==="
python -u amazon_gnn_models/src/train_hgat_item_churn.py

echo "=== JOB END ==="
date
