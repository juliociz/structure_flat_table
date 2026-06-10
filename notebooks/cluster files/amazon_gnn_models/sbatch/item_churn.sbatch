#!/bin/bash#!/
#SBATCH --job-name=gnn_item_churn
#SBATCH --error=gnn_item_churn.err
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00

echo "=============================================="
echo "=== SBATCH STARTED: ITEM-CHURN PIPELINE ======"
echo "Hostname: $(hostname)"
echo "Start time: $(date)"
echo "Current directory: $(pwd)"
echo "=============================================="

echo "=== Loading conda ==="
source ~/miniconda3/etc/profile.d/conda.sh

echo "=== Activating conda env ==="
conda activate gnn

echo "Conda env: $CONDA_DEFAULT_ENV"
echo "Python path: $(which python)"
echo "Python version:"
python --version

echo "=============================================="
echo "=== Moving to churn_project directory ========"
cd ~/churn_project
echo "Now in: $(pwd)"
echo "=============================================="

# --------------------------------------------------
# ONLY ITEM-CHURN MODELS
# --------------------------------------------------

echo "=== STEP 1: Training GraphSAGE (ITEM-CHURN) ==="
date
python train_graphsage_item_subgraph.py
echo "=== FINISHED GraphSAGE ITEM-CHURN ==="
date

echo "=============================================="

echo "=== STEP 2: Training R-GCN (ITEM-CHURN) ==="
date
python train_rgcn_item.py
echo "=== FINISHED R-GCN ITEM-CHURN ==="
date

echo "=============================================="

echo "=== STEP 3: Training HGT (ITEM-CHURN) ==="
date
python train_hgat_item_churn.py
echo "=== FINISHED HGT ITEM-CHURN ==="
date

echo "=============================================="
echo "=== ALL ITEM-CHURN TASKS COMPLETED =========="
echo "End time: $(date)"
echo "=============================================="
