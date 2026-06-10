import os
import time
import json
import gc
import torch
import polars as pl
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

CURRENT_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_DIR = os.path.dirname(MODEL_DIR)

DATA_DIR = os.path.join(PROJECT_DIR, "data")
GRAPH_DIR = os.path.join(MODEL_DIR, "results")
REPORT_DIR = os.path.join(MODEL_DIR, "logs")

os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

GRAPH_PATH = os.path.join(GRAPH_DIR, "hetero_amazon.pt")
REPORT_PATH = os.path.join(REPORT_DIR, "build_graph_report.json")


def main():
    start = time.time()
    report = {}

    print("\n=== STEP 1: Loading data ===", flush=True)

    users = pl.read_parquet(f"{DATA_DIR}/users.parquet")
    products = pl.read_parquet(f"{DATA_DIR}/products.parquet")
    reviews = pl.read_parquet(f"{DATA_DIR}/reviews.parquet")
    e_ur = pl.read_parquet(f"{DATA_DIR}/edges_user_review.parquet")
    e_rp = pl.read_parquet(f"{DATA_DIR}/edges_review_product.parquet")

    print("Loaded shapes:", users.shape, products.shape, reviews.shape, flush=True)

    users = users.with_row_index("user_idx")
    products = products.with_row_index("prod_idx")
    reviews = reviews.with_row_index("rev_idx")

    user_map_df = users.select(["customer_id", "user_idx"])
    prod_map_df = products.select(["product_id", "prod_idx"])
    rev_map_df = reviews.select(["review_id", "rev_idx"])

    print("Building features...", flush=True)

    user_x = torch.from_numpy(
        users.select(["review_count", "mean_rating", "verified_ratio"])
        .to_numpy().copy()
    ).float()

    prod_x = torch.from_numpy(
        products.select([
            "price", "category_id", "brand_id",
            "title_length", "description_length"
        ]).to_numpy().copy()
    ).float()

    reviews = reviews.with_columns(
        pl.col("dt").dt.epoch().alias("unix_timestamp")
    )

    rev_x = torch.from_numpy(
        reviews.select([
            "rating", "verified",
            "review_text_length", "summary_length",
            "unix_timestamp"
        ]).to_numpy().copy()
    ).float()

    print("Feature tensors built:", flush=True)

    del reviews
    gc.collect()

    print("\n=== STEP 2: CHURN (AUTO FIX) ===", flush=True)

    reviews_small = pl.read_parquet(
        f"{DATA_DIR}/reviews.parquet",
        columns=["customer_id", "product_id", "dt"]
    )

    reviews_small = reviews_small.with_columns(
        pl.col("dt").dt.epoch().alias("unix_timestamp")
    )

    min_ts = reviews_small["unix_timestamp"].min()
    max_ts = reviews_small["unix_timestamp"].max()

    window = 90 * 24 * 3600 * 1_000_000

    print("\n=== CUT-OFF SEARCH ===", flush=True)
    print("Time range:", min_ts, "→", max_ts)
    print("Window (μs):", window)
    print("Window (days):", window / (24 * 3600 * 1_000_000))

    valid_found = False

    # MODIFICATION: start earlier to improve class balance
    for frac in [0.7, 0.6, 0.5, 0.4]:
        cutoff = int(min_ts + frac * (max_ts - min_ts))

        past = reviews_small.filter(pl.col("unix_timestamp") <= cutoff)
        future = reviews_small.filter(pl.col("unix_timestamp") > cutoff)
        future_window = future.filter(pl.col("unix_timestamp") <= cutoff + window)

        print(f"\nTrying frac={frac}")
        print("Cutoff:", cutoff)
        print("Future window size:", future_window.shape[0])

        if future_window.shape[0] > 1000:
            print("Valid cutoff found")
            valid_found = True
            break

    if not valid_found:
        print("WARNING: fallback cutoff")
        cutoff = int(min_ts + 0.5 * (max_ts - min_ts))

    print("\n=== FINAL DECISION ===")
    print("Final cutoff:", cutoff)
    print("Final window (days):", 90)

    past = reviews_small.filter(pl.col("unix_timestamp") <= cutoff)
    future = reviews_small.filter(pl.col("unix_timestamp") > cutoff)
    future_window = future.filter(pl.col("unix_timestamp") <= cutoff + window)

    print("Final future window size:", future_window.shape[0])

    # ---------------- USER ----------------
    active_users = future_window.select("customer_id").unique()
    active_users = active_users.with_columns(pl.lit(1).alias("is_active"))

    last_u = past.group_by("customer_id").agg(
        pl.col("unix_timestamp").max().alias("last_ts")
    )

    last_u = last_u.join(active_users, on="customer_id", how="left")

    user_churn_final = last_u.with_columns(
        (pl.col("is_active").fill_null(0) == 0)
        .cast(pl.Float32)
        .alias("churn")
    )

    user_dist = user_churn_final["churn"].value_counts()
    print("\nUser churn distribution:", user_dist)

    user_counts = user_dist["count"].to_list()
    user_balance = min(user_counts) / max(user_counts)
    print("User balance ratio:", user_balance)

    # ---------------- ITEM ----------------
    active_products = future_window.select("product_id").unique()
    active_products = active_products.with_columns(pl.lit(1).alias("is_active"))

    last_p = past.group_by("product_id").agg(
        pl.col("unix_timestamp").max().alias("last_ts")
    )

    last_p = last_p.join(active_products, on="product_id", how="left")

    item_churn_final = last_p.with_columns(
        (pl.col("is_active").fill_null(0) == 0)
        .cast(pl.Float32)
        .alias("churn")
    )

    item_dist = item_churn_final["churn"].value_counts()
    print("\nItem churn distribution:", item_dist)

    item_counts = item_dist["count"].to_list()
    item_balance = min(item_counts) / max(item_counts)
    print("Item balance ratio:", item_balance)

    report["churn"] = {
        "cutoff": int(cutoff),
        "window_days": 90,
        "future_window_size": int(future_window.shape[0]),
        "user_distribution": user_dist.to_dict(as_series=False),
        "item_distribution": item_dist.to_dict(as_series=False),
        "user_balance_ratio": user_balance,
        "item_balance_ratio": item_balance
    }

    # ---------------- FINAL ASSIGN ----------------
    users = users.join(
        user_churn_final.select(["customer_id", "churn"]),
        on="customer_id",
        how="left"
    ).with_columns(pl.col("churn").fill_null(1))

    user_y = torch.from_numpy(users["churn"].to_numpy().copy()).float()

    products = products.join(
        item_churn_final.select(["product_id", "churn"]),
        on="product_id",
        how="left"
    ).with_columns(pl.col("churn").fill_null(1))

    prod_y = torch.from_numpy(products["churn"].to_numpy().copy()).float()

    del reviews_small
    gc.collect()

    print("\n=== EDGES ===")

    ur_np = e_ur.join(user_map_df, on="customer_id") \
        .join(rev_map_df, on="review_id") \
        .select(["user_idx", "rev_idx"]) \
        .to_numpy().astype("int64").T.copy()

    rp_np = e_rp.join(rev_map_df, on="review_id") \
        .join(prod_map_df, on="product_id") \
        .select(["rev_idx", "prod_idx"]) \
        .to_numpy().astype("int64").T.copy()

    ur_edge = torch.from_numpy(ur_np).long()
    rp_edge = torch.from_numpy(rp_np).long()

    print("\n=== GRAPH ===")

    data = HeteroData()
    data["user"].x = user_x
    data["product"].x = prod_x
    data["review"].x = rev_x

    data["user"].y = user_y
    data["product"].y = prod_y

    data["user", "wrote", "review"].edge_index = ur_edge
    data["review", "about", "product"].edge_index = rp_edge

    data = ToUndirected()(data)

    print(data)

    torch.save(data, GRAPH_PATH)

    report["runtime_sec"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print("\nDONE")
    print("Graph:", GRAPH_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
