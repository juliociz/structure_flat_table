#!/bin/bash
#SBATCH --job-name=prepare_build_gnn
#SBATCH --output=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/prepare_build_gnn_%j.out
#SBATCH --error=/home/infres/nnaranjo-25/churn_project/amazon_gnn_models/logs/prepare_build_gnn_%j.err
#SBATCH --partition=cpu-high
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --time=6:00:00
#SBATCH --export=NONE

echo "=============================================="
echo "=== SBATCH STARTED: PREPARE + BUILD GRAPH ===="
echo "Hostname: $(hostname)"
echo "Start time: $(date)"
echo "=============================================="

# ---------------------------------------------------------
# CLEAN ENVIRONMENT
# ---------------------------------------------------------

module purge 2>/dev/null

export HOME=/home/infres/nnaranjo-25

unset PYTHONPATH
unset PYTHONHOME

# ---------------------------------------------------------
# FORCE CORRECT PYTHON (NO CONDA ISSUES)
# ---------------------------------------------------------

PYTHON=/home/infres/nnaranjo-25/miniconda3/envs/pyg/bin/python

echo "=== Environment check ==="
echo "Python path: $PYTHON"
$PYTHON --version

$PYTHON -c "import torch; print('Torch:', torch.__version__)"
$PYTHON -c "import torch; print('CUDA available:', torch.cuda.is_available())"

echo "=============================================="
echo "Memory info:"
free -h
echo "=============================================="

cd /home/infres/nnaranjo-25/churn_project

# ---------------------------------------------------------
# STEP 1: PREPARE
# ---------------------------------------------------------

echo "=============================================="
echo "=== STEP 1: PREPARE ==="
date

$PYTHON -u amazon_gnn_models/src/prepare_amazon_gnn.py

echo "=== FINISHED PREPARE ==="
date

echo "=============================================="

# ---------------------------------------------------------
# STEP 2: BUILD GRAPH
# ---------------------------------------------------------

echo "=== STEP 2: BUILD GRAPH ==="
date

$PYTHON -u amazon_gnn_models/src/build_graph.py

echo "=== FINISHED BUILD GRAPH ==="
date

echo "=============================================="
echo "=== JOB COMPLETED ==="
echo "End time: $(date)"
echo "=============================================="
