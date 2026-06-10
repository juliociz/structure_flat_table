#!/bin/bash
#SBATCH --job-name=gnn_pipeline
#SBATCH --output=/home/nnaranjo-25/churn_project/amazon_gnn_models/logs/gnn_pipeline.out
#SBATCH --error=/home/nnaranjo-25/churn_project/amazon_gnn_models/logs/gnn_pipeline.err
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00

# Activate conda
source ~/miniconda3/bin/activate gnn

cd ~/churn_project

echo "=== STEP 1: Preparing node & edge tables ==="
python amazon_gnn_models/src/prepare_amazon_gnn.py

echo "=== STEP 2: Building PyG HeteroData graph ==="
python amazon_gnn_models/src/build_graph.py

# -------------------------------
# USER MODELS
# -------------------------------
echo "=== STEP 3: GraphSAGE USER-CHURN ==="
python amazon_gnn_models/src/train_graphsage_user_subgraph.py

echo "=== STEP 4: R-GCN USER-CHURN ==="
python amazon_gnn_models/src/train_rgcn_user.py

# -------------------------------
# ITEM MODELS
# -------------------------------
echo "=== STEP 5: GraphSAGE ITEM-CHURN ==="
python amazon_gnn_models/src/train_graphsage_item_churn.py

echo "=== STEP 6: R-GCN ITEM-CHURN ==="
python amazon_gnn_models/src/train_rgcn_item.py

# Optional HGAT
echo "=== STEP 7: HGAT USER-CHURN ==="
python amazon_gnn_models/src/train_hgat_user_churn.py

echo "=== STEP 8: HGAT ITEM-CHURN ==="
python amazon_gnn_models/src/train_hgat_item_churn.py

echo "=== ALL GNN TASKS COMPLETED ==="
