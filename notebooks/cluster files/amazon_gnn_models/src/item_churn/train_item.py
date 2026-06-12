import pandas as pd
import numpy as np

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# ============================================================
# 1. TRAINING FUNCTION WITH GRID SEARCH
# ============================================================

def train_with_search(model, param_grid, X, y, model_name):
    print(f"\n=== TRAINING {model_name} MODEL FOR ITEM-CHURN ===")

    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=3,
        n_jobs=-1
    )

    search.fit(X, y)

    best_model = search.best_estimator_
    preds = best_model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, preds)

    print(f">>> {model_name} — AUROC: {auc:.4f}")
    print(f"Best parameters: {search.best_params_}")

    return auc


# ============================================================
# 2. LOAD DATAFRAME
# ============================================================

print("\n=== LOADING ITEM-CHURN DATAFRAME ===")
df_item = pd.read_parquet("df_item.parquet")
print(f"df_item shape: {df_item.shape}")
print(df_item.head())


# ============================================================
# 3. PREPARE FEATURES AND TARGET
# ============================================================

print("\n=== PREPARING FEATURES AND TARGET (ITEM-CHURN) ===")
X = df_item.drop(columns=["churn"])
y = df_item["churn"]

print("Item churn distribution:")
print(y.value_counts())


# ============================================================
# 4. OPTIMIZED (FAST) PARAMETER GRIDS
# ============================================================

rf_params = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10],
    "min_samples_split": [2, 10]
}

xgb_params = {
    "n_estimators": [100, 200],
    "max_depth": [3, 6],
    "learning_rate": [0.05, 0.1]
}

lgb_params = {
    "n_estimators": [100, 200],
    "max_depth": [-1, 10],
    "learning_rate": [0.05, 0.1]
}

cat_params = {
    "iterations": [200, 400],
    "depth": [4, 6],
    "learning_rate": [0.05, 0.1]
}


# ============================================================
# 5. TRAIN ALL MODELS (ITEM-CHURN)
# ============================================================

rf_auc  = train_with_search(RandomForestClassifier(), rf_params, X, y, "RandomForest")
xgb_auc = train_with_search(XGBClassifier(eval_metric="logloss", tree_method="hist"), xgb_params, X, y, "XGBoost")
lgb_auc = train_with_search(LGBMClassifier(), lgb_params, X, y, "LightGBM")
cat_auc = train_with_search(CatBoostClassifier(verbose=False), cat_params, X, y, "CatBoost")


# ============================================================
# 6. FINAL RESULTS (ITEM-CHURN)
# ============================================================

print("\n====================================================")
print("============== FINAL RESULTS — ITEM-CHURN ==========")
print("====================================================")
print(f"RandomForest (ITEM): {rf_auc:.4f}")
print(f"XGBoost (ITEM):      {xgb_auc:.4f}")
print(f"LightGBM (ITEM):     {lgb_auc:.4f}")
print(f"CatBoost (ITEM):     {cat_auc:.4f}")
print("====================================================\n")
