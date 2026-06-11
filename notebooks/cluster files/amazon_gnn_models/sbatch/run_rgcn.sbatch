#!/bin/bash
#SBATCH --job-name=rgcn
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/rgcn_%j.out
#SBATCH --error=//home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/rgcn_%j.err


echo "=== JOB START ==="
date
echo "Hostname: $(hostname)"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyg

echo "Python: $(which python)"
python --version

echo "=== GPU INFO ==="
nvidia-smi

cd ~/churn_project

echo "=== RGCN USER ==="
python -u amazon_gnn_models/src/train_rgcn_user.py

echo "=== RGCN ITEM ==="
python -u amazon_gnn_models/src/train_rgcn_item.py

echo "=== JOB END ==="
date
