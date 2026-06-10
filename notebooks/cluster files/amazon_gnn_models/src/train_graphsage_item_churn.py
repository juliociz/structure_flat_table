import os
import json
import time
import torch
from torch import nn
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.loader import NeighborLoader
from sklearn.metrics import roc_auc_score
import numpy as np

# ---------------------------------------------------------
# PATH CONFIGURATION (FIXED)
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(__file__)          # src/
MODEL_DIR = os.path.dirname(CURRENT_DIR)         # amazon_gnn_models/
PROJECT_DIR = os.path.dirname(MODEL_DIR)         # churn_project/

GRAPH_PATH = os.path.join(MODEL_DIR, "results", "hetero_amazon.pt")
REPORT_DIR = os.path.join(MODEL_DIR, "logs")

os.makedirs(REPORT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(REPORT_DIR, "graphsage_item_churn_report.json")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# Subgraph filtering (temporal window + top-k reviews per user)
# ---------------------------------------------------------
def filter_subgraph(data, window_days=90, top_k=10):
    window = window_days * 24 * 3600

    # ✅ Raw timestamps (unknown unit)
    ts_raw = data["review"].x[:, 4]

    # ✅ Scaled timestamps (assuming microseconds → seconds)
    ts = ts_raw / 1_000_000

    cutoff_ts = ts.max()

    start_window = cutoff_ts - window
    end_window = cutoff_ts

    # ✅ DEBUG: show BOTH raw and scaled
    print("=== TIME DEBUG ===")

    print("--- RAW TIMESTAMPS ---")
    print("Min raw:", int(ts_raw.min().item()))
    print("Max raw:", int(ts_raw.max().item()))

    print("--- SCALED TIMESTAMPS (seconds) ---")
    print("Min:", int(ts.min().item()))
    print("Max:", int(ts.max().item()))

    print("--- WINDOW INFO ---")
    print("Cutoff:", int(cutoff_ts))
    print("Window days:", window_days)
    print("Start window:", int(start_window))
    print("End window:", int(end_window))

    mask_rev = (ts >= start_window) & (ts <= end_window)
    rev_in_window = mask_rev.nonzero(as_tuple=True)[0]

    print("Reviews in window:", rev_in_window.shape[0])

    if rev_in_window.numel() == 0:
        raise RuntimeError("No reviews found in the selected temporal window.")

    ur = data["user", "wrote", "review"].edge_index.to(device)
    user_ids = ur[0]
    review_ids = ur[1]

    mask_edges = torch.isin(review_ids, rev_in_window)
    user_ids = user_ids[mask_edges]
    review_ids = review_ids[mask_edges]

    unique_users = torch.unique(user_ids)
    final_reviews = []

    for u in unique_users:
        r = review_ids[user_ids == u]
        if r.numel() > top_k:
            r = r[:top_k]
        final_reviews.append(r)

    if len(final_reviews) == 0:
        raise RuntimeError("No user-review edges after top-k filtering.")

    final_reviews = torch.unique(torch.cat(final_reviews))

    rp = data["review", "about", "product"].edge_index.to(device)
    prod_raw = rp[1][torch.isin(rp[0], final_reviews)]
    unique_prods, counts = torch.unique(prod_raw, return_counts=True)
    prod_idx = unique_prods[counts >= 2]

    user_idx = ur[0][torch.isin(ur[1], final_reviews)].unique()

    sub = data.subgraph({
        "user": user_idx,
        "review": final_reviews,
        "product": prod_idx
    })

    print("Subgraph sizes (GraphSAGE subgraph):")
    print(" users:", sub["user"].x.size(0))
    print(" reviews:", sub["review"].x.size(0))
    print(" products:", sub["product"].x.size(0))

    return sub


# ---------------------------------------------------------
# Per-node-type encoders
# ---------------------------------------------------------
class HeteroFeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_lin = nn.Linear(3, 64)
        self.product_lin = nn.Linear(5, 64)
        self.review_lin = nn.Linear(5, 64)

    def forward(self, x_dict):
        return {
            "user": self.user_lin(x_dict["user"]),
            "product": self.product_lin(x_dict["product"]),
            "review": self.review_lin(x_dict["review"]),
        }


# ---------------------------------------------------------
# Base GraphSAGE
# ---------------------------------------------------------
class GraphSAGEBase(nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.lin(x)
        return x


# ---------------------------------------------------------
# ITEM-CHURN
# ---------------------------------------------------------
def train_graphsage_item_churn():
    start = time.time()

    report = {
        "epochs": []
    }

    report["config"] = {
        "model": "GraphSAGE",
        "task": "item_churn",
        "hidden_dim": 64,
        "num_layers": 2,
        "epochs": 5,
        "learning_rate": 5e-4,
        "batch_size": 2048,
        "num_neighbors": [10, 10],
        "top_k_reviews": 10,
        "window_days": 90
    }

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False)
    data = data.to(device)

    sub = filter_subgraph(data, window_days=90, top_k=10)

    report["dataset"] = {
        "num_users": int(sub["user"].x.size(0)),
        "num_items": int(sub["product"].x.size(0)),
        "num_reviews": int(sub["review"].x.size(0))
    }

    for ntype in ["user", "product", "review"]:
        x = sub[ntype].x.float()
        x = torch.nan_to_num(x, nan=0.0)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        sub[ntype].x = (x - mean) / std

    encoder = HeteroFeatureEncoder().to(device)
    base_model = GraphSAGEBase(hidden_channels=64, out_channels=1)
    model = to_hetero(base_model, sub.metadata(), aggr="mean").to(device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(model.parameters()),
        lr=5e-4
    )
    criterion = nn.BCEWithLogitsLoss()

    loader = NeighborLoader(
        sub,
        num_neighbors=[10, 10],
        batch_size=2048,
        input_nodes=("product", None)
    )

    print("Training GraphSAGE (ITEM-CHURN, sampled)...")

    for epoch in range(1, 6):
        model.train()
        encoder.train()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            x_dict = encoder(batch.x_dict)
            out_dict = model(x_dict, batch.edge_index_dict)

            # ✅ FIX: avoid scalar bug
            logits = out_dict["product"].view(-1)
            y = batch["product"].y.float()

            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)

            preds = torch.sigmoid(logits).detach().cpu().numpy()
            labels = y.detach().cpu().numpy()

            mask = ~np.isnan(preds)
            preds_clean = preds[mask]
            labels_clean = labels[mask]

            if preds_clean.size > 0:
                all_preds.append(preds_clean)
                all_labels.append(labels_clean)

        if len(all_preds) == 0:
            print(f"[GraphSAGE ITEM-CHURN] Epoch {epoch} | No valid predictions.")
            continue

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        auc = roc_auc_score(all_labels, all_preds)
        avg_loss = total_loss / all_labels.shape[0]

        print(f"[GraphSAGE ITEM-CHURN] Epoch {epoch} | Loss={avg_loss:.4f} | AUROC={auc:.4f}")

        report["epochs"].append({
            "epoch": epoch,
            "loss": float(avg_loss),
            "auroc": float(auc),
            "num_samples": int(all_labels.shape[0])
        })

    if len(report["epochs"]) > 0:
        report["final"] = {
            "best_auroc": float(max(e["auroc"] for e in report["epochs"]))
        }

    report["runtime_seconds"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nGraphSAGE report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_graphsage_item_churn()
