# Amazon RelBench Churn Prediction (GNN Models)

## Project Overview

This project implements **Graph Neural Network (GNN) models** for the RelBench *rel-amazon* dataset, focusing on:

* **User churn prediction**
* **Item (product) churn prediction**

Unlike the flat baseline, which requires manual feature engineering and table merging, this pipeline follows the **Relational Deep Learning (RDL)** paradigm:

* relational tables are converted into a **heterogeneous graph**
* entities (users, products, reviews) are represented as nodes
* interactions are represented as edges
* models learn representations directly via **message passing**

This allows the model to exploit the **structure of the relational database**, rather than relying on manually aggregated features.

***

## Data Preparation and Graph Construction

The GNN pipeline is split into two main stages:

1. Preparing relational data as node and edge tables
2. Building a heterogeneous graph for PyTorch Geometric

***

### Preparing Node and Edge Data (`prepare_amazon_gnn.py`)

This script transforms the raw relational dataset into graph-compatible tables.

#### Temporal Split and Churn Labels

As in the flat baseline, temporal consistency is enforced:

* timestamps are converted to a unified format
* a global **cutoff** is computed (60% of the timeline)
* the **future window (90 days)** is used to define churn

Churn labels are assigned as:

* `0` if the entity appears in the future window (active)
* `1` otherwise (churned)

This ensures that **labels are defined without leakage from the past data**.

***

#### Feature Construction

Features are computed from **past interactions only**.

For users:

* mean rating
* number of reviews
* verified ratio
* recent activity (last 30/90 days)
* recency (time since last interaction)

For products:

* price
* encoded category and brand
* text length (title, description)
* recency and recent activity

For reviews:

* rating
* verified flag
* text length features
* timestamp

Unlike the flat pipeline, **no aggregation to a single row per entity is required for modeling**, but summary features are still included to stabilize learning.

***

#### Graph Structure

The relational schema is converted into a **heterogeneous graph** with three node types:

* `user`
* `review`
* `product`

And two edge types:

* `user → review` (writes)
* `review → product` (about)

This forms a **bipartite-like structure with intermediate nodes (reviews)**:

```
user → review → product
```

***

#### Outputs

This stage produces:

* `users.parquet`
* `products.parquet`
* `reviews.parquet`
* `edges_user_review.parquet`
* `edges_review_product.parquet`
* `prepare_amazon_gnn_report.json`

***

#### Preparation Report Structure

```json
{
  "raw_shapes": {...},
  "processed_shapes": {...},

  "counts": {
    "n_users": int,
    "n_products": int,
    "n_reviews": int
  },

  "graph_stats": {
    "n_user_nodes": int,
    "n_product_nodes": int,
    "n_review_nodes": int,
    "n_edges_user_review": int,
    "n_edges_review_product": int
  },

  "degree_stats": {...},

  "churn_summary": {
    "user_churn_rate": float,
    "product_churn_rate": float
  },

  "feature_stats": {...},
  "runtime_seconds": float
}
```

This report is used for:

* graph diagnostics
* distribution checks
* ensuring consistency with the flat baseline

***

### Graph Construction (`build_graph.py`)

This script converts the processed tables into a **PyTorch Geometric `HeteroData` object**.

***

#### Node Features

Each node type is assigned a feature matrix:

* users: behavioral + temporal features
* products: metadata + temporal features
* reviews: interaction-level features

Features are normalized (mean/std) to improve training stability.

***

#### Edge Construction

Edges are converted from IDs to indices and stored as:

* `("user", "wrote", "review")`
* `("review", "about", "product")`

The graph is then converted to **undirected form** to allow bidirectional message passing.

***

#### Labels and Splits

Targets:

* `data["user"].y` → user churn
* `data["product"].y` → product churn

Masks are created:

* 70% train
* 15% validation
* 15% test

These masks are applied separately for users and products.

***

#### Output

* `hetero_amazon.pt` (full graph)
* `build_graph_report.json`

***

#### Graph Report Structure

```json
{
  "feature_shapes": {...},

  "graph_stats": {
    "n_user_nodes": int,
    "n_product_nodes": int,
    "n_review_nodes": int
  },

  "churn": {...},

  "degree_stats": {...},
  "graph_density": {...},

  "splits": {
    "train_size": int,
    "val_size": int,
    "test_size": int
  },

  "runtime_sec": float
}
```

***

## GNN Models

Three different architectures are implemented:

* **GraphSAGE**
* **Heterogeneous Graph Transformer (HGT)**
* **Relational GCN (R-GCN)**

Each is trained separately for the churn task. The same logic applies for user and item models.

***

### Training Pipeline (Shared Design)

All models follow the same training structure:

1. Load heterogeneous graph
2. Normalize features (train-only statistics)
3. Use **Neighbor Sampling** (`NeighborLoader`)
4. Train with binary cross-entropy loss
5. Evaluate using **AUROC**
6. Save structured JSON report

***

### Handling Imbalance

Churn is typically imbalanced. For GraphSAGE and HGT:

* class imbalance is handled with **positive class weighting**
* loss: `BCEWithLogitsLoss(pos_weight=...)`

***

### GraphSAGE

* Encoder maps each node type to a shared embedding space
* Message passing via 3 stacked `SAGEConv` layers
* Converted to heterogeneous model via `to_hetero`

Key idea:

> local neighborhood aggregation with inductive capability

***

### HGT (Heterogeneous Graph Transformer)

* Uses `HGTConv` layers with attention mechanisms
* Learns **relation-specific attention weights**
* Handles heterogeneity explicitly (different node/edge types)

Key idea:

> attention-based message passing across types and relations

***

### R-GCN

* Converts heterogeneous graph into a unified graph
* Uses relation-specific transformations (`RGCNConv`)
* Explicitly models edge types as relations

Key idea:

> relation-aware message passing with shared parameters

***

## Training Reports

Each model produces a structured JSON report.

***

### Report Structure

```json
{
  "meta": {
    "model_name": "...",
    "device": "...",
    "framework": "PyTorch Geometric"
  },

  "config": {
    "model": "...",
    "hidden_dim": int,
    "epochs": int,
    "batch_size": int
  },

  "dataset": {
    "num_users": int,
    "num_items": int,
    "num_reviews": int,
    "label_distribution": {...}
  },

  "splits": {...},

  "training": {
    "epochs": [
      {
        "epoch": int,
        "loss": float,
        "train_auroc": float,
        "val_auroc": float
      }
    ]
  },

  "evaluation": {
    "val": {
      "best_auroc": float,
      "best_epoch": int
    },
    "test": {
      "auroc": float,
      "num_samples": int
    }
  },

  "diagnostics": {
    "prediction_stats": {...}
  },

  "runtime": {
    "total_seconds": float
  }
}
```

***

### Use of Reports

These reports are designed for:

* model comparison (GraphSAGE vs HGT vs R-GCN)
* learning curve analysis
* plotting AUROC evolution
* benchmarking against flat models

***

## Experimental Logic

This pipeline replaces the flat baseline approach with a **graph-based learning framework**.

Key differences:

| Flat baseline              | GNN                     |
| -------------------------- | ----------------------- |
| manual feature engineering | learned representations |
| one row per entity         | multi-node graph        |
| no relational structure    | full relational graph   |
| static features            | dynamic message passing |

The GNN models:

* capture multi-hop interactions (user → review → product)
* exploit relational connectivity
* reduce reliance on handcrafted features

***

## Summary

This implementation provides a full GNN pipeline for churn prediction on relational data:

* conversion of relational tables to a heterogeneous graph
* feature construction with temporal constraints
* scalable training with neighbor sampling
* multiple GNN architectures
* structured experiment tracking via JSON reports

It enables direct comparison with the flat baseline and provides a foundation for further research in **Relational Deep Learning**.
