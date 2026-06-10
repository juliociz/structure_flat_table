import polars as pl
import os
import time
import json

DATA_DIR = os.path.expanduser("~/data")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE_DIR, "../results/preprocess")
os.makedirs(OUTDIR, exist_ok=True)

start_time = time.time()

# ============================================================
# 0. LOAD RAW DATA
# ============================================================

review = pl.read_parquet(f"{DATA_DIR}/review.parquet")
product = pl.read_parquet(f"{DATA_DIR}/product.parquet")
customer = pl.read_parquet(f"{DATA_DIR}/customer.parquet")

# ============================================================
# 1. MERGE
# ============================================================

df = (
    review
    .join(product, on="product_id", how="left")
    .join(customer, on="customer_id", how="left")
)

# ============================================================
# RECENCY FEATURES (MOST IMPORTANT FOR CHURN)
# ============================================================

df = df.sort(["customer_id", "review_time"])

df = df.with_columns([
    (
        pl.col("review_time") - pl.col("review_time").shift(1).over("customer_id")
    ).dt.total_seconds().alias("user_time_since_last_event")
])

df = df.sort(["product_id", "review_time"])

df = df.with_columns([
    (
        pl.col("review_time") - pl.col("review_time").shift(1).over("product_id")
    ).dt.total_seconds().alias("item_time_since_last_event")
])

# ============================================================
# 2. CHURN TARGETS
# ============================================================

df = df.sort(["customer_id", "review_time"])

df = df.with_columns([
    pl.col("review_time")
    .shift(-1)
    .over("customer_id")
    .alias("next_review_time_user")
])

df = df.with_columns([
    (
        (pl.col("next_review_time_user") - pl.col("review_time"))
        > pl.duration(days=90)
    )
    .fill_null(True)
    .cast(pl.Int8)
    .alias("target_user_churn")
])

df = df.sort(["product_id", "review_time"])

df = df.with_columns([
    pl.col("review_time")
    .shift(-1)
    .over("product_id")
    .alias("next_review_time_item")
])

df = df.with_columns([
    (
        (pl.col("next_review_time_item") - pl.col("review_time"))
        > pl.duration(days=90)
    )
    .fill_null(True)
    .cast(pl.Int8)
    .alias("target_item_churn")
])

# ============================================================
# 3. OTHER TARGETS (OPTIONAL AUX FEATURES)
# ============================================================

df = df.with_columns([
    (pl.col("rating") >= 4).cast(pl.Int8).alias("target_high_rating"),
    pl.col("verified").cast(pl.Int8).alias("target_verified"),
])

# ============================================================
# 4. TEMPORAL AGGREGATES (NO LEAKAGE)
# ============================================================

df = df.sort(["product_id", "review_time", "customer_id"])

df = df.with_columns([
    pl.col("rating").cum_sum().over("product_id").alias("product_rating_cumsum"),
    pl.col("rating").cum_count().over("product_id").alias("product_rating_count"),
    pl.col("rating").pow(2).cum_sum().over("product_id").alias("product_rating_sq_cumsum"),
    pl.col("verified").cum_sum().over("product_id").alias("product_verified_cumsum"),
])

df = df.with_columns([
    (pl.col("product_rating_cumsum") / pl.col("product_rating_count")).alias("product_rating_mean"),
    (pl.col("product_verified_cumsum") / pl.col("product_rating_count")).alias("product_verified_mean"),
])

df = df.with_columns([
    (
        (pl.col("product_rating_sq_cumsum") / pl.col("product_rating_count"))
        - pl.col("product_rating_mean") ** 2
    ).alias("product_rating_var")
])

df = df.with_columns([
    pl.col("product_rating_var").clip(lower_bound=0).sqrt().alias("product_rating_std")
])

df = df.with_columns([
    pl.col("rating").cum_sum().over("customer_id").alias("user_rating_cumsum"),
    pl.col("rating").cum_count().over("customer_id").alias("user_rating_count"),
    pl.col("rating").pow(2).cum_sum().over("customer_id").alias("user_rating_sq_cumsum"),
    pl.col("verified").cum_sum().over("customer_id").alias("user_verified_cumsum"),
])

df = df.with_columns([
    (pl.col("user_rating_cumsum") / pl.col("user_rating_count")).alias("user_rating_mean"),
    (pl.col("user_verified_cumsum") / pl.col("user_rating_count")).alias("user_verified_mean"),
])

df = df.with_columns([
    (
        (pl.col("user_rating_sq_cumsum") / pl.col("user_rating_count"))
        - pl.col("user_rating_mean") ** 2
    ).alias("user_rating_var")
])

df = df.with_columns([
    pl.col("user_rating_var").clip(lower_bound=0).sqrt().alias("user_rating_std")
])

# ============================================================
# 5. TIME FEATURES
# ============================================================

df = df.with_columns([
    pl.col("review_time").dt.year().alias("review_year"),
    pl.col("review_time").dt.month().alias("review_month"),
    pl.col("review_time").dt.weekday().alias("review_dayofweek"),
    (pl.col("review_time").cast(pl.Int64) // 1_000_000_000).alias("review_timestamp")
])

# ============================================================
# 6. SIMPLE CATEGORY HANDLING
# ============================================================

if df.schema["category"] == pl.List(pl.Utf8):
    df = df.with_columns(pl.col("category").list.join(" > ").alias("category"))

# ============================================================
# 7. BASIC ENCODING
# ============================================================

df = df.with_columns([
    pl.col("category").cast(pl.Categorical),
    pl.col("brand").cast(pl.Categorical),
])

# ============================================================
# 8. TEXT LENGTH (LIGHT SIGNAL)
# ============================================================

df = df.with_columns([
    pl.col("review_text").str.len_bytes().alias("review_text_len"),
])

# ============================================================
# 9. LIGHTWEIGHT EDA REPORT (USEFUL + FAST)
# ============================================================

report = {}

report["shape"] = df.shape

# churn distributions
report["target_user_churn_dist"] = df["target_user_churn"].value_counts().to_dict(as_series=False)
report["target_item_churn_dist"] = df["target_item_churn"].value_counts().to_dict(as_series=False)

# churn rates (important!)
report["target_user_churn_rate"] = float(df["target_user_churn"].mean())
report["target_item_churn_rate"] = float(df["target_item_churn"].mean())

# time coverage
report["time_range"] = {
    "min": str(df["review_time"].min()),
    "max": str(df["review_time"].max())
}

# key features summary
key_cols = [
    "user_time_since_last_event",
    "item_time_since_last_event",
    "user_rating_mean",
    "product_rating_mean"
]

report["feature_summary"] = {}

for col in key_cols:
    if col in df.columns:
        report["feature_summary"][col] = {
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
            "min": float(df[col].min()),
            "max": float(df[col].max())
        }

# missing values check
report["null_counts"] = {
    col: int(df[col].null_count())
    for col in ["user_time_since_last_event", "item_time_since_last_event"]
    if col in df.columns
}

# dataset size insight
report["n_users"] = df["customer_id"].n_unique()
report["n_items"] = df["product_id"].n_unique()

report["runtime_sec"] = round(time.time() - start_time, 2)

with open(os.path.join(OUTDIR, "preprocess_report.json"), "w") as f:
    json.dump(report, f, indent=4)

# ============================================================
# 10. SAVE FINAL DATASET
# ============================================================

df.write_parquet(f"{DATA_DIR}/review_flat_relbench.parquet")

print("DONE.")
