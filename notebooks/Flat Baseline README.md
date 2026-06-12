# Amazon RelBench Churn Prediction (Flat Baseline)

## Project Overview

This project studies **entity classification tasks** from the RelBench *rel-amazon* dataset, focusing on:

* **User churn**: predict whether a user will stop reviewing products in the next 3 months
* **Item churn**: predict whether a product will stop receiving reviews in the next 3 months

The goal of this first experiment is to build a **strong flat (tabular) baseline** using traditional machine learning methods before moving to a **Graph Neural Network (GNN)** model.

Relational databases like Amazon’s are naturally multi-table and structured. However, standard machine learning models cannot directly operate on relational data. Therefore, this project follows a classical pipeline:

1. Merge relational tables
2. Engineer temporal and behavioral features
3. Train tabular models
4. Evaluate and log results in structured reports

This baseline will later be compared with a **Relational Deep Learning (RDL)** approach based on GNNs.

***

## Data Processing Pipeline (`preprocess_amazon.py`)

The preprocessing script is responsible for transforming the relational dataset into flat tabular datasets suitable for machine learning.

### Data Loading and Merging

Three tables are loaded:

* `review` (interactions, timestamps, ratings)
* `product` (metadata such as price, category)
* `customer`

These tables are joined using foreign keys (`product_id`, `customer_id`) to produce a single dataset. This step mimics the traditional SQL-based feature engineering pipeline.

***

### Temporal Modeling and Split

A key requirement of the churn task is **temporal consistency**.

* All timestamps are converted to a unified numeric format
* A global **cutoff timestamp** is computed (60% of the timeline)
* Data is split into:
  * **past**: used for feature computation
  * **future window (90 days)**: used to define churn labels

This prevents **data leakage**, ensuring that no future information is used to build features.

***

### Churn Label Construction

Churn is defined following the RelBench setup.

* A user is labeled as *active* if they appear in the future window
* Otherwise, they are labeled as *churned*
* The same logic is applied to products

This results in two targets:

* `target_user_churn`
* `target_item_churn`

***

### Feature Engineering

Features are computed exclusively from the **past data**.

#### Behavioral Features

* Mean and standard deviation of ratings
* Number of interactions
* Verified purchase ratio
* Last observed rating

#### Temporal Features

* Recency (time since last interaction)
* Activity in the last 30 and 90 days
* Lifespan (time between first and last interaction)
* Interaction frequency (reviews per day)

#### Dynamic Features

* Average time gap between interactions
* Variability of interaction timing

#### Metadata Features

* Product category and brand (encoded)
* Review text length

***

### Aggregation

The relational data is converted into tabular format through aggregation:

* Group by `customer_id` to create one row per user
* Group by `product_id` to create one row per product

This produces two final datasets:

* user-level dataset for user churn prediction
* product-level dataset for item churn prediction

***

### Outputs

* `user_churn_tabular_v2_features.parquet`
* `item_churn_tabular_v2_features.parquet`
* `preprocess_report_v2_features.json`

***

### Preprocessing Report Structure

The preprocessing step produces a JSON report used for analysis and reproducibility:

```json
{
  "n_users": int,
  "n_products": int,
  "user_churn_dist": {...},
  "item_churn_dist": {...},
  "user_churn_rate": float,
  "item_churn_rate": float,
  "feature_summary": {...},
  "time_range": {
    "min": "...",
    "max": "..."
  },
  "cutoff": int,
  "window_days": 90,
  "runtime_sec": float
}
```

This report is later used to:

* analyze class imbalance
* monitor preprocessing changes
* generate tables and plots

***

## Model Training (`train_user_churn.py`, `train_item_churn.py`)

Two separate scripts are used to train models for each task.

### Data Preparation

* Load preprocessed parquet files
* Remove identifier columns (`customer_id`, `product_id`)
* Ensure binary targets
* Encode categorical variables as integers

The dataset is converted to NumPy arrays for compatibility with scikit-learn models.

***

### Train / Validation / Test Split

Data is split into:

* 70% training
* 15% validation
* 15% testing

The split is stratified to preserve class balance.

***

### Models

Four standard tabular models are evaluated:

* Random Forest
* XGBoost
* LightGBM
* CatBoost

Hyperparameters are optimized using grid search with 3-fold cross-validation, maximizing AUROC.

For gradient boosting models (XGBoost, LightGBM), early stopping is applied using the validation set.

***

### Evaluation

Models are evaluated on the validation set using:

* AUROC (main metric)
* F1 score
* Precision and Recall
* Accuracy
* Balanced Accuracy

The best model is selected based on validation AUROC and then evaluated on the test set.

***

### Output Reports

Both scripts generate structured JSON reports saved in:

* `results/user_churn/`
* `results/item_churn/`

#### Example Structure

```json
{
  "dataset": {
    "n_samples": int,
    "n_features": int,
    "positive_rate": float
  },
  "split": {
    "train_size": int,
    "val_size": int,
    "test_size": int
  },
  "models": {
    "ModelName": {
      "val": {
        "AUROC": float,
        "F1": float,
        "Precision": float,
        "Recall": float,
        "Accuracy": float,
        "BalancedAccuracy": float
      },
      "best_params": {...},
      "test": {...}
    }
  }
}
```

These reports are designed for:

* comparison between models
* visualization (tables, plots)
* experiment tracking

***

## Experimental Logic

This first experiment follows a traditional machine learning approach:

* relational tables are manually merged
* features are explicitly engineered
* temporal logic is handled manually
* models operate on tabular data

While effective, this process is labor-intensive and does not fully exploit the relational structure of the data.

The next step in the project is to replace this pipeline with a **Graph Neural Network (GNN)** model under the Relational Deep Learning framework, where:

* entities become nodes
* relations become edges
* message passing replaces manual feature engineering

This baseline therefore serves as a reference point to evaluate the benefits of GNN-based methods.

***

## Summary

This project implements a complete flat baseline for churn prediction on relational data, including:

* consistent temporal splitting
* leakage-free feature construction
* strong tabular models
* structured experiment reports

It establishes a reproducible and interpretable foundation for comparison with future graph-based models.