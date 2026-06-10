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

    review = review.with_columns([
        pl.col("review_text").str.len_bytes().alias("review_text_length"),
        pl.col("summary").str.len_bytes().alias("summary_length"),
    ])

    product = product.with_columns([
        pl.col("title").str.len_bytes().alias("title_length"),
        pl.col("description").str.len_bytes().alias("description_length"),
    ])

    # ---------------------------------------------------------
    # STEP 5: User aggregates (FIXED VERSION)
    # ---------------------------------------------------------
    print("\n=== STEP 5: Computing user aggregates (fixed) ===", flush=True)

    review = review.with_columns(
        pl.col("review_time").cast(pl.Datetime("us")).alias("dt")
    )

    review = review.sort(["customer_id", "dt"])

    user_stats = (
        review.group_by("customer_id")
        .agg([
            pl.col("rating").mean().alias("mean_rating"),
            pl.col("rating").count().alias("review_count"),
            pl.col("verified").cast(pl.Int8).mean().alias("verified_ratio")
        ])
    )

    print(f"Computed user aggregates: {user_stats.shape}", flush=True)

    # ---------------------------------------------------------
    # STEP 6: Assign review_id
    # ---------------------------------------------------------
    print("\n=== STEP 6: Assigning review_id ===", flush=True)

    review = review.with_row_index("review_id")

    # ---------------------------------------------------------
    # STEP 7: Save node tables
    # ---------------------------------------------------------
    print("\n=== STEP 7: Saving node tables ===", flush=True)

    users = (
        customer.join(user_stats, on="customer_id", how="left")
                .fill_null(0)
    )

    users.write_parquet(f"{OUT_DIR}/users.parquet")
    print(f"Users saved: {users.shape}", flush=True)

    products = product.select([
        "product_id", "price", "category_id", "brand_id",
        "title_length", "description_length"
    ])

    products.write_parquet(f"{OUT_DIR}/products.parquet")
    print(f"Products saved: {products.shape}", flush=True)

    reviews = review.select([
        "review_id", "customer_id", "product_id",
        "rating", "verified",
        "review_text_length", "summary_length",
        "dt"
    ])

    reviews.write_parquet(f"{OUT_DIR}/reviews.parquet")
    print(f"Reviews saved: {reviews.shape}", flush=True)

    # ---------------------------------------------------------
    # STEP 8: Save edge tables
    # ---------------------------------------------------------
    print("\n=== STEP 8: Saving edge tables ===", flush=True)

    edge_user_review = review.select(["customer_id", "review_id"])
    edge_review_product = review.select(["review_id", "product_id"])

    edge_user_review.write_parquet(f"{OUT_DIR}/edges_user_review.parquet")
    edge_review_product.write_parquet(f"{OUT_DIR}/edges_review_product.parquet")

    print("Edge tables saved", flush=True)

    # ---------------------------------------------------------
    # STEP 9: EDA + REPORT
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

    # ---------------------------------------------------------
    # ADDITIONAL GRAPH / GNN EDA (NEW)
    # ---------------------------------------------------------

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

    report["runtime_seconds"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"Report saved at: {REPORT_PATH}", flush=True)

    print("\n=== DATA PREPARATION COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
