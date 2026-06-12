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
REPORT_DIR = os.path.join(MODEL_DIR, "results")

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

    print("Loaded shapes:", users.shape, products.shape, reviews.shape)

    # ---------------------------------------------------------
    # ADD INDEXES
    # ---------------------------------------------------------

    users = users.with_row_index("user_idx")
    products = products.with_row_index("prod_idx")
    reviews = reviews.with_row_index("rev_idx")

    user_map_df = users.select(["customer_id", "user_idx"])
    prod_map_df = products.select(["product_id", "prod_idx"])
    rev_map_df = reviews.select(["review_id", "rev_idx"])

    # ---------------------------------------------------------
    # FEATURE BUILDING
    # ---------------------------------------------------------

    print("\n=== STEP 2: Building features ===")

    user_x = torch.from_numpy(
        users.select([
            "review_count",
            "mean_rating",
            "verified_ratio",
            "time_since_last_user",
            "reviews_last_30d",
            "reviews_last_90d"
        ]).to_numpy().copy()
    ).float()

    prod_x = torch.from_numpy(
        products.select([
            "price",
            "category_id",
            "brand_id",
            "title_length",
            "description_length",
            "time_since_last_product",
            "reviews_last_30d",
            "reviews_last_90d"
        ]).to_numpy().copy()
    ).float()

    reviews = reviews.with_columns([
        pl.col("dt").dt.epoch().alias("ts")
    ])

    max_ts = reviews["ts"].max()

    reviews = reviews.with_columns([
        (max_ts - pl.col("ts")).alias("time_since_review")
    ])

    rev_x = torch.from_numpy(
        reviews.select([
            "rating",
            "verified",
            "review_text_length",
            "summary_length",
            "time_since_review"
        ]).to_numpy().copy()
    ).float()

    print("Feature shapes:")
    print(" users:", user_x.shape)
    print(" products:", prod_x.shape)
    print(" reviews:", rev_x.shape)

    report["feature_shapes"] = {
        "user_features": int(user_x.shape[1]),
        "product_features": int(prod_x.shape[1]),
        "review_features": int(rev_x.shape[1])
    }

    # ---------------------------------------------------------
    # NORMALIZATION
    # ---------------------------------------------------------

    def normalize(x):
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        return (x - mean) / std

    user_x = normalize(user_x)
    prod_x = normalize(prod_x)
    rev_x = normalize(rev_x)

    print("Normalization done")

    report["feature_distribution_after_norm"] = {
        "user_mean": float(user_x.mean()),
        "user_std": float(user_x.std()),
        "product_mean": float(prod_x.mean()),
        "product_std": float(prod_x.std()),
        "review_mean": float(rev_x.mean()),
        "review_std": float(rev_x.std())
    }

    del reviews
    gc.collect()

    # ---------------------------------------------------------
    # LABELS
    # ---------------------------------------------------------

    print("\n=== STEP 3: Using precomputed churn ===")

    user_y = torch.from_numpy(users["churn"].to_numpy()).float()
    prod_y = torch.from_numpy(products["churn"].to_numpy()).float()

    user_dist = users["churn"].value_counts()
    item_dist = products["churn"].value_counts()

    report["churn"] = {
        "user_distribution": user_dist.to_dict(as_series=False),
        "item_distribution": item_dist.to_dict(as_series=False),
        "user_churn_rate": float(user_y.mean()),
        "item_churn_rate": float(prod_y.mean())
    }

    # ---------------------------------------------------------
    # GRAPH STATS
    # ---------------------------------------------------------

    report["graph_stats"] = {
        "n_user_nodes": int(users.shape[0]),
        "n_product_nodes": int(products.shape[0]),
        "n_review_nodes": int(e_ur.shape[0]),
        "n_edges_user_review": int(e_ur.shape[0]),
        "n_edges_review_product": int(e_rp.shape[0])
    }

    report["graph_density"] = {
        "user_review_density": float(e_ur.shape[0] / users.shape[0]),
        "review_product_density": float(e_rp.shape[0] / products.shape[0])
    }

    user_degree = e_ur.group_by("customer_id").len()
    product_degree = e_rp.group_by("product_id").len()

    report["degree_stats"] = {
        "users": {
            "mean": float(user_degree["len"].mean()),
            "std": float(user_degree["len"].std()),
            "max": int(user_degree["len"].max())
        },
        "products": {
            "mean": float(product_degree["len"].mean()),
            "std": float(product_degree["len"].std()),
            "max": int(product_degree["len"].max())
        }
    }

    # ---------------------------------------------------------
    # EDGES
    # ---------------------------------------------------------

    print("\n=== STEP 5: Building edges ===")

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

    # ---------------------------------------------------------
    # GRAPH BUILD
    # ---------------------------------------------------------

    data = HeteroData()

    data["user"].x = user_x
    data["product"].x = prod_x
    data["review"].x = rev_x

    data["user"].y = user_y
    data["product"].y = prod_y

    data["user", "wrote", "review"].edge_index = ur_edge
    data["review", "about", "product"].edge_index = rp_edge

    data = ToUndirected()(data)

    # SPLITS (USER)
    num_users = data["user"].num_nodes

    train_mask = torch.zeros(num_users, dtype=torch.bool)
    val_mask = torch.zeros(num_users, dtype=torch.bool)
    test_mask = torch.zeros(num_users, dtype=torch.bool)

    train_mask[:int(0.7 * num_users)] = True
    val_mask[int(0.7 * num_users):int(0.85 * num_users)] = True
    test_mask[int(0.85 * num_users):] = True

    data["user"].train_mask = train_mask
    data["user"].val_mask = val_mask
    data["user"].test_mask = test_mask

    # ✅ ✅ ✅ FIX ADDED: PRODUCT MASKS (ONLY CHANGE)

    num_products = data["product"].num_nodes

    train_mask_p = torch.zeros(num_products, dtype=torch.bool)
    val_mask_p = torch.zeros(num_products, dtype=torch.bool)
    test_mask_p = torch.zeros(num_products, dtype=torch.bool)

    train_mask_p[:int(0.7 * num_products)] = True
    val_mask_p[int(0.7 * num_products):int(0.85 * num_products)] = True
    test_mask_p[int(0.85 * num_products):] = True

    data["product"].train_mask = train_mask_p
    data["product"].val_mask = val_mask_p
    data["product"].test_mask = test_mask_p

    # ✅ ✅ ✅ END FIX

    report["splits"] = {
        "train_size": int(train_mask.sum()),
        "val_size": int(val_mask.sum()),
        "test_size": int(test_mask.sum())
    }

    # ---------------------------------------------------------
    # SAVE
    # ---------------------------------------------------------

    torch.save(data, GRAPH_PATH)

    report["runtime_sec"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print("\n DONE")
    print("Graph:", GRAPH_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
