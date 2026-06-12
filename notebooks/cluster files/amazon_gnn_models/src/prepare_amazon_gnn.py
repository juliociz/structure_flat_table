import os
import time
import json
import polars as pl

# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_DIR = os.path.dirname(MODEL_DIR)

RAW_DIR = os.path.expanduser("~/data")
OUT_DIR = os.path.join(PROJECT_DIR, "data")
REPORT_DIR = os.path.join(MODEL_DIR, "logs")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(REPORT_DIR, "prepare_amazon_gnn_report.json")


def main():

    start = time.time()
    report = {}

    print("\n=== STEP 1: Loading raw parquet tables ===", flush=True)

    review = pl.read_parquet(f"{RAW_DIR}/review.parquet")
    product = pl.read_parquet(f"{RAW_DIR}/product.parquet")
    customer = pl.read_parquet(f"{RAW_DIR}/customer.parquet")

    print(f"Loaded review:   {review.shape}", flush=True)
    print(f"Loaded product:  {product.shape}", flush=True)
    print(f"Loaded customer: {customer.shape}", flush=True)

    report["raw_shapes"] = {
        "review": review.shape,
        "product": product.shape,
        "customer": customer.shape
    }

    # ---------------------------------------------------------
    # STEP 1.5: TEMPORAL SPLIT (CRITICAL)
    # ---------------------------------------------------------

    print("\n=== STEP 1.5: Temporal split ===", flush=True)

    review = review.with_columns(
        pl.col("review_time").cast(pl.Datetime("us")).alias("dt")
    )

    review = review.with_columns(
        pl.col("dt").dt.epoch().alias("ts")
    )

    min_ts = review["ts"].min()
    max_ts = review["ts"].max()

    window = 90 * 24 * 3600 * 1_000_000

    cutoff = int(min_ts + 0.6 * (max_ts - min_ts))

    print("Min ts:", min_ts)
    print("Max ts:", max_ts)
    print("Cutoff:", cutoff)

    review_past = review.filter(pl.col("ts") <= cutoff)

    print("Total reviews:", review.shape)
    print("Past reviews:", review_past.shape)

    report["cutoff"] = int(cutoff)

    # ---------------------------------------------------------
    # STEP 1.6: FUTURE WINDOW + CHURN (CRITICAL)
    # ---------------------------------------------------------

    print("\n=== STEP 1.6: Creating churn labels ===", flush=True)

    review_future = review.filter(pl.col("ts") > cutoff)

    review_future_window = review_future.filter(
        pl.col("ts") <= cutoff + window
    )

    active_users = review_future_window.select("customer_id").unique()
    active_products = review_future_window.select("product_id").unique()

    # ---------------------------------------------------------
    # STEP 2: Fix category column
    # ---------------------------------------------------------

    print("\n=== STEP 2: Fixing category column ===", flush=True)

    if product.schema.get("category") == pl.List(pl.Utf8):
        product = product.with_columns(
            pl.col("category").list.join(" > ").alias("category")
        )
        print("Converted category list to string", flush=True)
    else:
        print("Category already string-like", flush=True)

    # ---------------------------------------------------------
    # STEP 3: Encode categorical columns
    # ---------------------------------------------------------

    print("\n=== STEP 3: Encoding categorical columns ===", flush=True)

    product = product.with_columns([
        pl.col("category").cast(pl.Categorical).alias("category_cat"),
        pl.col("brand").cast(pl.Categorical).alias("brand_cat"),
    ])

    product = product.with_columns([
        pl.col("category_cat").to_physical().alias("category_id"),
        pl.col("brand_cat").to_physical().alias("brand_id"),
    ])

    # ---------------------------------------------------------
    # STEP 4: Text length features
    # ---------------------------------------------------------

    print("\n=== STEP 4: Adding text-length features ===", flush=True)

    review_past = review_past.with_columns([
        pl.col("review_text").str.len_bytes().alias("review_text_length"),
        pl.col("summary").str.len_bytes().alias("summary_length"),
    ])

    product = product.with_columns([
        pl.col("title").str.len_bytes().alias("title_length"),
        pl.col("description").str.len_bytes().alias("description_length"),
    ])

    # ---------------------------------------------------------
    # STEP 5: User aggregates
    # ---------------------------------------------------------

    print("\n=== STEP 5: Computing user aggregates ===", flush=True)

    review_past = review_past.sort(["customer_id", "dt"])

    user_stats = (
        review_past.group_by("customer_id")
        .agg([
            pl.col("rating").mean().alias("mean_rating"),
            pl.col("rating").count().alias("review_count"),
            pl.col("verified").cast(pl.Int8).mean().alias("verified_ratio")
        ])
    )

    print(f"User stats shape: {user_stats.shape}", flush=True)
    
    
    # ---------------------------------------------------------
    # STEP 5.3: Recent activity features (CRITICAL FOR CHURN)
    # ---------------------------------------------------------

    print("\n=== STEP 5.3: Recent activity features ===", flush=True)

    review_past = review_past.with_columns(
        (
            ((cutoff - pl.col("ts")).clip(lower_bound=0) / (24 * 3600 * 1_000_000))
            
        ).alias("days_to_cutoff")
    )

    user_recent = (
        review_past.group_by("customer_id")
        .agg([
            (pl.col("days_to_cutoff") <= 30).sum().alias("reviews_last_30d"),
            (pl.col("days_to_cutoff") <= 90).sum().alias("reviews_last_90d"),
            pl.len().alias("total_reviews"),
        ])
    )

    product_recent = (
        review_past.group_by("product_id")
        .agg([
            (pl.col("days_to_cutoff") <= 30).sum().alias("reviews_last_30d"),
            (pl.col("days_to_cutoff") <= 90).sum().alias("reviews_last_90d"),
            pl.len().alias("total_reviews"),
        ])
    )
    

    
    # ---------------------------------------------------------
    # STEP 5.5: RECENCY FEATURES (CRITICAL)
    # ---------------------------------------------------------

    print("\n=== STEP 5.5: Recency features ===", flush=True)

    user_last = (
        review_past.group_by("customer_id")
        .agg(pl.col("ts").max().alias("last_ts"))
    )

    user_last = user_last.with_columns(
        (cutoff - pl.col("last_ts")).alias("time_since_last_user")
    )

    product_last = (
        review_past.group_by("product_id")
        .agg(pl.col("ts").max().alias("last_ts"))
    )

    product_last = product_last.with_columns(
        (cutoff - pl.col("last_ts")).alias("time_since_last_product")
    )

    print("User recency sample:")
    print(user_last.head(5))

    print("Product recency sample:")
    print(product_last.head(5))

    # ---------------------------------------------------------
    # STEP 6: Assign review_id
    # ---------------------------------------------------------

    print("\n=== STEP 6: Assigning review_id ===", flush=True)

    review_past = review_past.with_row_index("review_id")

    # ---------------------------------------------------------
    # STEP 7: Save node tables
    # ---------------------------------------------------------

    print("\n=== STEP 7: Saving node tables ===", flush=True)

    users = (
    customer
    .join(user_stats, on="customer_id", how="left")
    .join(user_last.select(["customer_id", "time_since_last_user"]),
          on="customer_id", how="left")
    .join(user_recent, on="customer_id", how="left")   #  NUEVO
    .fill_null(0)
    )

    #  ADD CHURN LABEL
    active_user_ids = active_users["customer_id"].to_list()

    users = users.with_columns(
        pl.when(pl.col("customer_id").is_in(active_user_ids))
        .then(0)
        .otherwise(1)
        .alias("churn")
    )

    print("Users sample:")
    print(users.head(3))

    users.write_parquet(f"{OUT_DIR}/users.parquet")
    print(f"Users saved: {users.shape}", flush=True)

    products = (
    product.select([
        "product_id", "price", "category_id", "brand_id",
        "title_length", "description_length"
    ])
    .join(product_last.select(["product_id", "time_since_last_product"]),
          on="product_id", how="left")
    .join(product_recent, on="product_id", how="left")  #  NUEVO
    .fill_null(0)
    )

    #  ADD CHURN LABEL
    #  ADD CHURN LABEL for products (use list for faster membership checks)
    active_product_ids = active_products["product_id"].to_list()

    products = products.with_columns(
        pl.when(pl.col("product_id").is_in(active_product_ids))
        .then(0)
        .otherwise(1)
        .alias("churn")
    )

    print("Products sample:")
    print(products.head(3))

    products.write_parquet(f"{OUT_DIR}/products.parquet")
    print(f"Products saved: {products.shape}", flush=True)

    reviews = review_past.select([
        "review_id", "customer_id", "product_id",
        "rating", "verified",
        "review_text_length", "summary_length",
        "dt"
    ])

    print("Reviews sample:")
    print(reviews.head(3))

    reviews.write_parquet(f"{OUT_DIR}/reviews.parquet")
    print(f"Reviews saved: {reviews.shape}", flush=True)

    # ---------------------------------------------------------
    # STEP 8: Save edge tables
    # ---------------------------------------------------------

    print("\n=== STEP 8: Saving edge tables ===", flush=True)

    edge_user_review = review_past.select(["customer_id", "review_id"])
    edge_review_product = review_past.select(["review_id", "product_id"])

    edge_user_review.write_parquet(f"{OUT_DIR}/edges_user_review.parquet")
    edge_review_product.write_parquet(f"{OUT_DIR}/edges_review_product.parquet")

    print("Edge tables saved", flush=True)

    print("Edges debug:")
    print(edge_user_review.head(3))
    print(edge_review_product.head(3))

    # ---------------------------------------------------------
    # STEP 9: EDA + REPORT (UNCHANGED)
    # ---------------------------------------------------------

    print("\n=== STEP 9: Building JSON EDA report ===", flush=True)

    report["processed_shapes"] = {
        "users": users.shape,
        "products": products.shape,
        "reviews": reviews.shape
    }

    report["counts"] = {
        "n_users": int(users["customer_id"].n_unique()),
        "n_products": int(products["product_id"].n_unique()),
        "n_reviews": int(reviews.shape[0])
    }

    report["feature_stats"] = {}

    for col in ["rating", "review_text_length", "summary_length"]:
        if col in reviews.columns:
            report["feature_stats"][col] = {
                "mean": float(reviews[col].mean()),
                "std": float(reviews[col].std()),
                "min": float(reviews[col].min()),
                "max": float(reviews[col].max())
            }

    report["time_range"] = {
        "min": str(reviews["dt"].min()),
        "max": str(reviews["dt"].max())
    }

    report["graph_stats"] = {
        "n_user_nodes": int(users["customer_id"].n_unique()),
        "n_product_nodes": int(products["product_id"].n_unique()),
        "n_review_nodes": int(reviews.shape[0]),
        "n_edges_user_review": int(edge_user_review.shape[0]),
        "n_edges_review_product": int(edge_review_product.shape[0]),
    }

    user_degree = edge_user_review.group_by("customer_id").count()
    product_degree = edge_review_product.group_by("product_id").count()

    report["degree_stats"] = {
        "users": {
            "mean": float(user_degree["count"].mean()),
            "std": float(user_degree["count"].std()),
            "max": int(user_degree["count"].max())
        },
        "products": {
            "mean": float(product_degree["count"].mean()),
            "std": float(product_degree["count"].std()),
            "max": int(product_degree["count"].max())
        }
    }

    report["null_counts"] = {
        "users": {c: int(users[c].null_count()) for c in users.columns},
        "products": {c: int(products[c].null_count()) for c in products.columns},
        "reviews": {c: int(reviews[c].null_count()) for c in reviews.columns},
    }

    report["activity_summary"] = {
        "reviews_per_user_mean": float(user_degree["count"].mean()),
        "reviews_per_user_max": int(user_degree["count"].max()),
    }

    report["consistency_checks"] = {
        "n_unique_users": int(users["customer_id"].n_unique()),
        "n_unique_products": int(products["product_id"].n_unique())
    }
    
    report["churn_summary"] = {
        "user_churn_rate": float(users["churn"].mean()),
        "product_churn_rate": float(products["churn"].mean()),
        "user_churn_dist": users["churn"].value_counts().to_dict(as_series=False),
        "product_churn_dist": products["churn"].value_counts().to_dict(as_series=False)
    }
    report["user_feature_stats"] = {
        col: {
            "mean": float(users[col].mean()),
            "std": float(users[col].std()),
        }
        for col in [
            "review_count",
            "mean_rating",
            "verified_ratio",
            "time_since_last_user",
            "reviews_last_30d",
            "reviews_last_90d"
        ]
    }
    report["product_feature_stats"] = {
        col: {
            "mean": float(products[col].mean()),
            "std": float(products[col].std()),
        }
        for col in [
            "price",
            "time_since_last_product",
            "reviews_last_30d",
            "reviews_last_90d"
        ]
    }

    report["activity_summary_extended"] = {
        "users_reviews_last_30d_mean": float(users["reviews_last_30d"].mean()),
        "users_reviews_last_90d_mean": float(users["reviews_last_90d"].mean()),
        "products_reviews_last_30d_mean": float(products["reviews_last_30d"].mean()),
        "products_reviews_last_90d_mean": float(products["reviews_last_90d"].mean()),
    }

    report["runtime_seconds"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"Report saved at: {REPORT_PATH}", flush=True)

    print("\n=== DATA PREPARATION COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
