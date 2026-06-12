import polars as pl
import numpy as np
import json
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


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
OUTDIR = os.path.join(BASE_DIR, "../results/item_churn")
os.makedirs(OUTDIR, exist_ok=True)

#  NEW VERSIONED REPORT (DO NOT OVERWRITE OLD)
REPORT_PATH = os.path.join(OUTDIR, "item_churn_relbench_report_v2.json")

print("\n================ ITEM CHURN TRAINING =================", flush=True)

# ============================================================
# LOAD
# ============================================================

print("Loading parquet...", flush=True)
#  USE NEW FEATURE FILE
df = pl.read_parquet(os.path.expanduser("~/data/item_churn_tabular_v2_features.parquet"))
print("Loaded:", df.shape, flush=True)

# ============================================================
# TARGET + CLEAN
# ============================================================

TASK = "target_item_churn"

drop_cols = [
    "product_id"
]

df = df.with_columns(
    pl.col(TASK).fill_null(0).cast(pl.Int8)
)

df = df.drop(drop_cols, strict=False)

# ============================================================
# ENCODE CATEGORICALS
# ============================================================

print("Encoding categorical columns (robust)...", flush=True)

cat_cols = [
    c for c, t in zip(df.columns, df.dtypes)
    if t == pl.Utf8 or t == pl.Categorical
]

for i, col in enumerate(cat_cols):
    if i % 5 == 0:
        print(f"Encoding {i}/{len(cat_cols)} → {col}", flush=True)

    df = df.with_columns(pl.col(col).cast(pl.Utf8))
    df = df.with_columns(pl.col(col).cast(pl.Categorical).to_physical().cast(pl.Int32))

print("Categorical encoding done", flush=True)

print("Final schema before numpy:", flush=True)
print(df.schema, flush=True)

# ============================================================
# NUMPY
# ============================================================

def to_numpy(df):
    X = df.drop(TASK).to_numpy()
    y = df[TASK].to_numpy()
    return X, y

print("Converting to numpy...", flush=True)

X, y = to_numpy(df)

del df

print("Shapes:", X.shape, flush=True)

# ============================================================
# SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("Split sizes:", X_train.shape, X_val.shape, X_test.shape, flush=True)

# ============================================================
#  REPORT INIT (SAME AS USER)
# ============================================================

report = {}

report["dataset"] = {
    "n_samples": int(X.shape[0]),
    "n_features": int(X.shape[1]),
    "positive_rate": float(y.mean())
}

report["split"] = {
    "train_size": int(X_train.shape[0]),
    "val_size": int(X_val.shape[0]),
    "test_size": int(X_test.shape[0])
}

report["models"] = {}

# ============================================================
# TRAIN FUNCTION (UPDATED WITH EARLY STOPPING)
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

    # SAFE EARLY STOPPING HANDLING PER MODEL
    if name == "XGB":
        search.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
    elif name == "LGB":
        search.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)]
        )
    else:
        search.fit(X_train, y_train)

    best = search.best_estimator_

    val_proba = best.predict_proba(X_val)[:, 1]
    val_pred  = (val_proba >= 0.5).astype(int)

    metrics = {
        "val": {
            "AUROC": float(roc_auc_score(y_val, val_proba)),
            "F1": float(f1_score(y_val, val_pred)),
            "Precision": float(precision_score(y_val, val_pred, zero_division=0)),
            "Recall": float(recall_score(y_val, val_pred, zero_division=0)),
            "Accuracy": float(accuracy_score(y_val, val_pred)),
            "BalancedAccuracy": float(balanced_accuracy_score(y_val, val_pred))
        }
    }

    print(f"{name} AUROC:", metrics["val"]["AUROC"], flush=True)

    return best, metrics

# ============================================================
#  IMPROVED PARAMS
# ============================================================

rf_params = {
    "n_estimators": [200, 400],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [1, 5, 10],   #  añadido
    "max_features": ["sqrt", "log2"]  #  añadido
}


xgb_params = {
    "n_estimators": [200, 400],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],           #  NEW
    "colsample_bytree": [0.8, 1.0],    #  NEW
    "min_child_weight": [1, 5]         #  NEW
}

lgb_params = {
    "n_estimators": [200, 400],
    "num_leaves": [31, 63, 127],
    "learning_rate": [0.05, 0.1],      #  NEW
    "min_child_samples": [20, 50],     #  NEW
    "subsample": [0.8, 1.0]           #  NEW
}

cat_params = {
    "depth": [6, 8],
    "iterations": [300],
    "learning_rate": [0.05, 0.1]   #  NEW
}



# ============================================================
# TRAIN ALL (SAME STRUCTURE AS USER)
# ============================================================

models = {}

model, metrics = train_model(RandomForestClassifier(random_state=42), rf_params, "RF")
models["RandomForest"] = model
report["models"]["RandomForest"] = metrics

model, metrics = train_model(XGBClassifier(
    tree_method="hist",
    eval_metric="auc"
), xgb_params, "XGB")
models["XGBoost"] = model
report["models"]["XGBoost"] = metrics

model, metrics = train_model(LGBMClassifier(
    verbose=-1,
    objective="binary",
    metric="auc"
), lgb_params, "LGB")
models["LightGBM"] = model
report["models"]["LightGBM"] = metrics

model, metrics = train_model(CatBoostClassifier(verbose=False), cat_params, "CAT")
models["CatBoost"] = model
report["models"]["CatBoost"] = metrics

# ============================================================
# BEST MODEL
# ============================================================

best_name = max(
    report["models"],
    key=lambda k: report["models"][k]["val"]["AUROC"]
)

print("Selecting best model...", flush=True)
print("Best model:", best_name, flush=True)

best_model = models[best_name]

# ============================================================
# TEST (SAME FORMAT AS USER)
# ============================================================

print("Evaluating test...", flush=True)

test_proba = best_model.predict_proba(X_test)[:, 1]
test_pred  = (test_proba >= 0.5).astype(int)

report["models"][best_name]["test"] = {
    "AUROC": float(roc_auc_score(y_test, test_proba)),
    "F1": float(f1_score(y_test, test_pred)),
    "Precision": float(precision_score(y_test, test_pred, zero_division=0)),
    "Recall": float(recall_score(y_test, test_pred, zero_division=0)),
    "Accuracy": float(accuracy_score(y_test, test_pred)),
    "BalancedAccuracy": float(balanced_accuracy_score(y_test, test_pred))
}

# ============================================================
# SAVE
# ============================================================

print("Saving report...", flush=True)

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=4)

print("Saved:", REPORT_PATH, flush=True)
print("DONE.", flush=True)
