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
#  NEW: TIME + CUTOFF (MATCH GNN)
# ============================================================

df = df.with_columns(
    pl.col("review_time").cast(pl.Datetime("us")).alias("dt")
)

df = df.with_columns(
    pl.col("dt").dt.epoch().alias("unix_timestamp")
)

min_ts = df["unix_timestamp"].min()
max_ts = df["unix_timestamp"].max()

window = 90 * 24 * 3600 * 1_000_000

cutoff = int(min_ts + 0.6 * (max_ts - min_ts))
print("Cutoff:", cutoff)

cutoff_dt = pl.from_epoch(pl.lit(cutoff), time_unit="us")

past = df.filter(pl.col("unix_timestamp") <= cutoff)
future = df.filter(pl.col("unix_timestamp") > cutoff)

future_window = future.filter(
    pl.col("unix_timestamp") <= cutoff + window
)



# ============================================================
#  NEW: RELBENCH-STYLE CHURN
# ============================================================

# USER
active_users = (
    future_window
    .select("customer_id")
    .unique()
    .with_columns(pl.lit(1).alias("is_active"))
)

user_all = past.select("customer_id").unique()


print("\n--- USER DEBUG ---")
print("user_all columns:", user_all.columns)
print("active_users columns:", active_users.columns)

tmp_user = user_all.join(active_users, on="customer_id", how="left")

print("after join columns:", tmp_user.columns)
print("after join sample:\n", tmp_user.head(5))

assert "is_active" in tmp_user.columns, "ERROR: is_active missing after join"

user_churn = (
    user_all
    .join(active_users, on="customer_id", how="left")
    .with_columns(
        (pl.col("is_active").fill_null(0) == 0)
        .cast(pl.Int8)
        .alias("target_user_churn")
    )
    .select(["customer_id", "target_user_churn"])
)

# PRODUCT
active_products = (
    future_window
    .select("product_id")
    .unique()
    .with_columns(pl.lit(1).alias("is_active"))
)

product_all = past.select("product_id").unique()



print("\n--- PRODUCT DEBUG ---")
print("product_all columns:", product_all.columns)
print("active_products columns:", active_products.columns)

tmp_product = product_all.join(active_products, on="product_id", how="left")

print("after join columns:", tmp_product.columns)
print("after join sample:\n", tmp_product.head(5))

assert "is_active" in tmp_product.columns, "ERROR: is_active missing after join"

product_churn = (
    product_all
    .join(active_products, on="product_id", how="left")
    .with_columns(
        (pl.col("is_active").fill_null(0) == 0)
        .cast(pl.Int8)
        .alias("target_item_churn")
    )
    .select(["product_id", "target_item_churn"])
)

# ============================================================
# 3. OTHER TARGETS (OPTIONAL AUX FEATURES)  KEPT
# ============================================================

df = df.with_columns([
    (pl.col("rating") >= 4).cast(pl.Int8).alias("target_high_rating"),
    pl.col("verified").cast(pl.Int8).alias("target_verified"),
])

# ============================================================
# 4. TEMPORAL AGGREGATES (NO LEAKAGE)  REMOVED
# ============================================================

# Removed the OOM-prone cumulative aggregation block:
# - cum_sum().over("product_id")
# - cum_count().over("product_id")
# - pow(2).cum_sum().over("product_id")
# - cum_sum().over("customer_id")
#
# This block creates multiple full-size intermediate columns and can blow memory
# for 15M rows. The feature pipeline now relies on grouped user/product aggregates
# later, which avoids per-row state explosion.

# ============================================================
# 5–8 (TIME / CATEGORY / TEXT)  KEPT
# ============================================================

df = df.with_columns([
    pl.col("review_time").dt.year().alias("review_year"),
    pl.col("review_time").dt.month().alias("review_month"),
    pl.col("review_time").dt.weekday().alias("review_dayofweek"),
    (pl.col("review_time").cast(pl.Int64) // 1_000_000_000).alias("review_timestamp")
])

if df.schema["category"] == pl.List(pl.Utf8):
    df = df.with_columns(pl.col("category").list.join(" > ").alias("category"))

df = df.with_columns([
    pl.col("category").cast(pl.Categorical),
    pl.col("brand").cast(pl.Categorical),
])

df = df.with_columns([
    pl.col("review_text").str.len_bytes().alias("review_text_len"),
])

# ============================================================
#  NEW: AGGREGATION (KEY STEP)
# ============================================================

# ============================================================
#  NEW: AGGREGATION (KEY STEP) — OPTIMIZED + SAFE
# ============================================================

# ---------------------------
# USER FEATURES
# ---------------------------

user_df = (
    past.group_by("customer_id")
    .agg([

        # ===== BASELINE FEATURES =====
        pl.col("rating").mean().alias("rating_mean"),
        pl.col("rating").std().alias("rating_std"),
        pl.col("verified").mean().alias("verified_ratio"),
        pl.len().alias("num_reviews"),

        pl.col("review_time").max().alias("last_review_time"),

        (pl.col("review_time").max() - pl.col("review_time").min())
        .dt.total_days().alias("user_lifespan_days"),

        (pl.len() /
         ((pl.col("review_time").max() - pl.col("review_time").min())
          .dt.total_days().clip_min(1))
        ).alias("reviews_per_day"),

        pl.col("user_time_since_last_event").mean().alias("avg_gap"),
        pl.col("user_time_since_last_event").std().alias("std_gap"),

        (pl.col("days_to_cutoff") <= 30).sum().alias("reviews_last_30d"),
        (pl.col("days_to_cutoff") <= 90).sum().alias("reviews_last_90d"),

        pl.col("rating").tail(5).mean().alias("last5_rating_mean"),
        pl.col("verified").tail(5).mean().alias("last5_verified_ratio"),

        pl.col("rating").last().alias("last_rating"),

        # ===== ✅ HIGH-IMPACT CHURN FEATURES =====

        # recent activity (VERY IMPORTANT)
        (pl.col("days_to_cutoff") <= 7).sum().alias("active_last_7d"),
        (pl.col("days_to_cutoff") <= 30).sum().alias("active_last_30d"),

        # diversity (engagement)
        pl.col("product_id").n_unique().alias("num_unique_products"),

        # behavioral trend
        (pl.col("rating").last() - pl.col("rating").mean()).alias("rating_trend"),

        # burst behavior (computed as count first)
        (pl.col("user_time_since_last_event") <= 3600).sum().alias("burst_count"),

        # time-decayed rating (recent events matter more)
        (
            (pl.col("rating") * pl.exp(-pl.col("days_to_cutoff") / 30)).sum()
            / pl.exp(-pl.col("days_to_cutoff") / 30).sum()
        ).alias("decayed_rating_mean"),
    ])
    .with_columns([
        # recency (CRITICAL feature)
        (cutoff_dt - pl.col("last_review_time")).dt.total_days().alias("recency_days"),

        # convert burst to ratio
        (pl.col("burst_count") / pl.col("num_reviews")).alias("burst_ratio"),
    ])
    .drop(["last_review_time", "burst_count"])
)

user_df = user_df.join(user_churn, on="customer_id")


# ---------------------------
# PRODUCT FEATURES
# ---------------------------

product_df = (
    past.group_by("product_id")
    .agg([

        # ===== BASELINE FEATURES =====
        pl.col("rating").mean().alias("rating_mean"),
        pl.col("rating").std().alias("rating_std"),
        pl.col("verified").mean().alias("verified_ratio"),
        pl.len().alias("num_reviews"),
        pl.col("price").mean().alias("price_mean"),

        pl.col("review_time").max().alias("last_review_time"),

        (pl.col("review_time").max() - pl.col("review_time").min())
        .dt.total_days().alias("item_lifespan_days"),

        (pl.len() /
         ((pl.col("review_time").max() - pl.col("review_time").min())
          .dt.total_days().clip_min(1))
        ).alias("reviews_per_day"),

        pl.col("item_time_since_last_event").mean().alias("avg_gap"),
        pl.col("item_time_since_last_event").std().alias("std_gap"),

        (pl.col("days_to_cutoff") <= 30).sum().alias("reviews_last_30d"),
        (pl.col("days_to_cutoff") <= 90).sum().alias("reviews_last_90d"),

        pl.col("rating").tail(5).mean().alias("last5_rating_mean"),
        pl.col("verified").tail(5).mean().alias("last5_verified_ratio"),

        pl.col("rating").last().alias("last_rating"),

        # ===== ✅ HIGH-IMPACT CHURN FEATURES =====

        # engagement (number of users)
        pl.col("customer_id").n_unique().alias("num_unique_users"),

        # recent activity
        (pl.col("days_to_cutoff") <= 7).sum().alias("active_last_7d"),
        (pl.col("days_to_cutoff") <= 30).sum().alias("active_last_30d"),

        # trend
        (pl.col("rating").last() - pl.col("rating").mean()).alias("rating_trend"),

        # decay
        (
            (pl.col("rating") * pl.exp(-pl.col("days_to_cutoff") / 30)).sum()
            / pl.exp(-pl.col("days_to_cutoff") / 30).sum()
        ).alias("decayed_rating_mean"),
    ])
    .with_columns([
        (cutoff_dt - pl.col("last_review_time")).dt.total_days().alias("recency_days")
    ])
    .drop("last_review_time")
)

product_df = product_df.join(product_churn, on="product_id")


# ---------------------------
# FINAL CHECKS
# ---------------------------

print("\n--- FINAL DATA CHECK ---")
print("user_df shape:", user_df.shape)
print("product_df shape:", product_df.shape)

print("user churn rate:", user_df["target_user_churn"].mean())
print("product churn rate:", product_df["target_item_churn"].mean())

# ============================================================
# 9. REPORT  slightly adapted
# ============================================================

report = {}

# sizes
report["n_users"] = user_df.shape[0]
report["n_products"] = product_df.shape[0]

# churn distributions
report["user_churn_dist"] = user_df["target_user_churn"].value_counts().to_dict(as_series=False)
report["item_churn_dist"] = product_df["target_item_churn"].value_counts().to_dict(as_series=False)

# churn rates
report["user_churn_rate"] = float(user_df["target_user_churn"].mean())
report["item_churn_rate"] = float(product_df["target_item_churn"].mean())

# feature summary
report["feature_summary"] = {
    "user_rating_mean_avg": float(user_df["rating_mean"].mean()),
    "user_rating_mean_std": float(user_df["rating_mean"].std()),
    "product_rating_mean_avg": float(product_df["rating_mean"].mean()),
    "product_rating_mean_std": float(product_df["rating_mean"].std()),
}

# time info
report["time_range"] = {
    "min": str(df["review_time"].min()),
    "max": str(df["review_time"].max())
}

# experiment setup
report["cutoff"] = int(cutoff)
report["window_days"] = 90

# performance metadata
report["runtime_sec"] = round(time.time() - start_time, 2)


with open(os.path.join(OUTDIR, "preprocess_report.json"), "w") as f:
    json.dump(report, f, indent=4)

# ============================================================
#  10. SAVE FINAL DATASETS
# ============================================================

user_df.write_parquet(f"{DATA_DIR}/user_churn_tabular.parquet")
product_df.write_parquet(f"{DATA_DIR}/item_churn_tabular.parquet")

print("DONE.")