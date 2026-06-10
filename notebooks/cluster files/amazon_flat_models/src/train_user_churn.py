import polars as pl
import numpy as np
import json
import os
import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE_DIR, "../results/user_churn")
os.makedirs(OUTDIR, exist_ok=True)

REPORT_PATH = os.path.join(OUTDIR, "user_churn_relbench_report.json")

print("\n================ USER CHURN TRAINING =================", flush=True)

# ============================================================
# LOAD
# ============================================================

print("Loading parquet...", flush=True)
df = pl.read_parquet(os.path.expanduser("~/data/review_flat_relbench.parquet"))
print("Loaded:", df.shape, flush=True)

df = df.drop([
    "review_text", "summary", "title", "description"
], strict=False)

df = df.with_columns(
    pl.from_epoch(pl.col("review_timestamp")).alias("review_time")
)

# ============================================================
# SPLIT
# ============================================================

train_cutoff = datetime.datetime(2015, 1, 1)
test_cutoff  = datetime.datetime(2016, 1, 1)

train = df.filter(pl.col("review_time") < train_cutoff)
val   = df.filter((pl.col("review_time") >= train_cutoff) &
                  (pl.col("review_time") < test_cutoff))
test  = df.filter(pl.col("review_time") >= test_cutoff)

del df

print("Split done:", flush=True)
print(train.shape, val.shape, test.shape, flush=True)

# ============================================================
# TARGET + CLEAN
# ============================================================

TASK = "target_user_churn"

drop_cols = [
    "customer_id",
    "product_id",
    "review_time",
    "next_review_time_user",
    "next_review_time_item"
]

def prepare(df):
    df = df.with_columns(
        pl.col(TASK).fill_null(0).cast(pl.Int8)
    )
    return df.drop(drop_cols, strict=False)

train = prepare(train)
val   = prepare(val)
test  = prepare(test)

# ============================================================
# ENCODE CATEGORICALS
# ============================================================

print("Encoding categorical columns (robust)...", flush=True)

cat_cols = [
    c for c, t in zip(train.columns, train.dtypes)
    if t == pl.Utf8 or t == pl.Categorical
]

for i, col in enumerate(cat_cols):
    if i % 5 == 0:
        print(f"Encoding {i}/{len(cat_cols)} → {col}", flush=True)

    train = train.with_columns(pl.col(col).cast(pl.Utf8))
    val   = val.with_columns(pl.col(col).cast(pl.Utf8))
    test  = test.with_columns(pl.col(col).cast(pl.Utf8))

    train = train.with_columns(pl.col(col).cast(pl.Categorical).to_physical().cast(pl.Int32))
    val   = val.with_columns(pl.col(col).cast(pl.Categorical).to_physical().cast(pl.Int32))
    test  = test.with_columns(pl.col(col).cast(pl.Categorical).to_physical().cast(pl.Int32))

print("Categorical encoding done ✅", flush=True)

print("Final schema before numpy:", flush=True)
print(train.schema, flush=True)

# ============================================================
# NUMPY
# ============================================================

def to_numpy(df):
    X = df.drop(TASK).to_numpy()
    y = df[TASK].to_numpy()
    return X, y

print("Converting to numpy...", flush=True)

X_train, y_train = to_numpy(train)
X_val, y_val     = to_numpy(val)
X_test, y_test   = to_numpy(test)

del train, val, test

print("Shapes:", X_train.shape, flush=True)

# ============================================================
# TRAIN
# ============================================================

def train_model(model, params, name):

    print(f"\n=== TRAINING {name} ===", flush=True)

    search = GridSearchCV(
        model,
        params,
        scoring="roc_auc",
        cv=3,
        n_jobs=1,
        verbose=1
    )

    search.fit(X_train, y_train)

    best = search.best_estimator_

    val_proba = best.predict_proba(X_val)[:, 1]
    val_pred  = (val_proba >= 0.5).astype(int)

    metrics = {
        "AUROC": float(roc_auc_score(y_val, val_proba)),
        "F1": float(f1_score(y_val, val_pred)),
        "Precision": float(precision_score(y_val, val_pred)),
        "Recall": float(recall_score(y_val, val_pred)),
        "Accuracy": float(accuracy_score(y_val, val_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_val, val_pred)),
        "ConfusionMatrix": confusion_matrix(y_val, val_pred).tolist(),
        "ClassificationReport": classification_report(y_val, val_pred, output_dict=True),
        "BestParams": search.best_params_
    }

    print(f"{name} AUROC:", metrics["AUROC"], flush=True)

    return best, metrics

# ============================================================
# PARAMS
# ============================================================

rf_params = {"n_estimators": [150], "max_depth": [10]}
xgb_params = {"n_estimators": [200], "max_depth": [5]}
lgb_params = {"n_estimators": [200]}
cat_params = {"iterations": [200], "depth": [5]}

# ============================================================
# TRAIN ALL
# ============================================================

report = {}
models = {}

# ✅ FIXED KEYS
models["RandomForest"], report["RandomForest"] = train_model(RandomForestClassifier(), rf_params, "RF")
models["XGBoost"],     report["XGBoost"]     = train_model(XGBClassifier(tree_method="hist"), xgb_params, "XGB")
models["LightGBM"],    report["LightGBM"]    = train_model(LGBMClassifier(), lgb_params, "LGB")
models["CatBoost"],    report["CatBoost"]    = train_model(CatBoostClassifier(verbose=False), cat_params, "CAT")

# ============================================================
# BEST MODEL
# ============================================================

best_name = max(report, key=lambda k: report[k]["AUROC"])

print("Selecting best model...", flush=True)
print("Available model keys:", list(models.keys()), flush=True)
print("Report keys:", list(report.keys()), flush=True)
print("Best model based on validation AUROC:", best_name, flush=True)

best_model = models[best_name]

print("Best model:", best_name, flush=True)

# ============================================================
# TEST
# ============================================================

print("Evaluating test...", flush=True)

test_proba = best_model.predict_proba(X_test)[:, 1]
test_pred  = (test_proba >= 0.5).astype(int)

report["test"] = {
    "BestModel": best_name,
    "AUROC": float(roc_auc_score(y_test, test_proba)),
    "F1": float(f1_score(y_test, test_pred)),
    "Precision": float(precision_score(y_test, test_pred)),
    "Recall": float(recall_score(y_test, test_pred)),
    "Accuracy": float(accuracy_score(y_test, test_pred)),
    "BalancedAccuracy": float(balanced_accuracy_score(y_test, test_pred)),
    "ConfusionMatrix": confusion_matrix(y_test, test_pred).tolist(),
    "ClassificationReport": classification_report(y_test, test_pred, output_dict=True)
}

# ============================================================
# SAVE
# ============================================================

print("Saving report...", flush=True)

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=4)

print("Saved:", REPORT_PATH, flush=True)
print("DONE.", flush=True)
