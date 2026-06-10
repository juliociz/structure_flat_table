#!/bin/bash
#SBATCH --job-name=graphsage
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/graphsage_%j.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/graphsage_%j.err

echo "=== JOB START ==="
date
echo "Hostname: $(hostname)"

# Load conda properly
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyg

echo "Python: $(which python)"
python --version

cd ~/churn_project

echo "=== GraphSAGE USER ==="
python -u amazon_gnn_models/src/train_graphsage_user_subgraph.py

echo "=== GraphSAGE ITEM ==="
python -u amazon_gnn_models/src/train_graphsage_item_churn.py

echo "=== JOB END ==="
date
