import os
import json
import time
import torch
from torch import nn
from torch_geometric.nn import RGCNConv
from sklearn.metrics import roc_auc_score
import numpy as np


# ---------------------------------------------------------
# PATH CONFIGURATION (FIXED)
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_DIR = os.path.dirname(MODEL_DIR)

GRAPH_PATH = os.path.join(MODEL_DIR, "results", "hetero_amazon.pt")
REPORT_DIR = os.path.join(MODEL_DIR, "logs")

os.makedirs(REPORT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(REPORT_DIR, "rgcn_user_churn_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# Subgraph filtering (same logic as GraphSAGE)
# ---------------------------------------------------------
def filter_subgraph(data, cutoff_ts=1420070400, window_days=90, top_k=10):
    window = window_days * 24 * 3600

    ts = data["review"].x[:, 4]
    mask_rev = (ts >= cutoff_ts - window) & (ts <= cutoff_ts + window)
    rev_in_window = mask_rev.nonzero(as_tuple=True)[0]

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

    print("Subgraph sizes (R-GCN subgraph):")
    print(" users:", sub["user"].x.size(0))
    print(" reviews:", sub["review"].x.size(0))
    print(" products:", sub["product"].x.size(0))

    return sub


# ---------------------------------------------------------
# R-GCN model
# ---------------------------------------------------------
class RGCNModel(nn.Module):
    def __init__(self, user_dim, prod_dim, rev_dim, embed_dim=32, num_relations=2):
        super().__init__()

        self.proj_user = nn.Linear(user_dim, embed_dim)
        self.proj_prod = nn.Linear(prod_dim, embed_dim)
        self.proj_rev = nn.Linear(rev_dim, embed_dim)

        self.conv1 = RGCNConv(embed_dim, embed_dim, num_relations=num_relations)
        self.conv2 = RGCNConv(embed_dim, embed_dim, num_relations=num_relations)
        self.lin = nn.Linear(embed_dim, 1)

    def forward(self, data):
        user_x = torch.nan_to_num(data["user"].x.float(), nan=0.0)
        prod_x = torch.nan_to_num(data["product"].x.float(), nan=0.0)
        rev_x = torch.nan_to_num(data["review"].x.float(), nan=0.0)

        user_x = self.proj_user(user_x)
        prod_x = self.proj_prod(prod_x)
        rev_x = self.proj_rev(rev_x)

        x = torch.cat([user_x, prod_x, rev_x], dim=0)

        num_users = user_x.size(0)
        num_prods = prod_x.size(0)

        ur = data["user", "wrote", "review"].edge_index
        rp = data["review", "about", "product"].edge_index

        ur_src = ur[0]
        ur_dst = ur[1] + num_users + num_prods

        rp_src = rp[0] + num_users + num_prods
        rp_dst = rp[1] + num_users

        edge_index = torch.cat(
            [
                torch.stack([ur_src, ur_dst], dim=0),
                torch.stack([rp_src, rp_dst], dim=0),
            ],
            dim=1
        )

        edge_type = torch.cat([
            torch.zeros(ur.size(1), dtype=torch.long, device=edge_index.device),
            torch.ones(rp.size(1), dtype=torch.long, device=edge_index.device),
        ])

        x = self.conv1(x, edge_index, edge_type).relu()
        x = self.conv2(x, edge_index, edge_type).relu()
        x = self.lin(x)

        return x.squeeze(), num_users


# ---------------------------------------------------------
# USER-CHURN TRAINING
# ---------------------------------------------------------
def train_rgcn_user_churn():
    start = time.time()

    report = {
        "epochs": []
    }

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------
    report["config"] = {
        "model": "RGCN",
        "task": "user_churn",
        "embedding_dim": 32,
        "num_relations": 2,
        "epochs": 5,
        "learning_rate": 5e-4,
        "top_k_reviews": 10,
        "window_days": 90
    }

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False)
    data = data.to(device)

    sub = filter_subgraph(data, window_days=90, top_k=10)

    # ---------------------------------------------------------
    # Dataset summary
    # ---------------------------------------------------------
    report["dataset"] = {
        "num_users": int(sub["user"].x.size(0)),
        "num_items": int(sub["product"].x.size(0)),
        "num_reviews": int(sub["review"].x.size(0))
    }

    # normalize features
    for ntype in ["user", "product", "review"]:
        x = sub[ntype].x.float()
        x = torch.nan_to_num(x, nan=0.0)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        sub[ntype].x = (x - mean) / std

    print("DEBUG: after filter_subgraph and normalization")
    print(" users:", sub["user"].x.size(0))
    print(" reviews:", sub["review"].x.size(0))
    print(" products:", sub["product"].x.size(0))

    model = RGCNModel(
        user_dim=sub["user"].x.size(1),
        prod_dim=sub["product"].x.size(1),
        rev_dim=sub["review"].x.size(1),
        embed_dim=32,
        num_relations=2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()

    print("Training R-GCN for USER-CHURN...")

    for epoch in range(1, 6):
        model.train()
        optimizer.zero_grad()

        out, num_users = model(sub)
        logits = out[:num_users]

        y = sub["user"].y.to(device).float()

        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        preds = torch.sigmoid(logits).detach().cpu().numpy()
        labels = y.detach().cpu().numpy()

        mask = ~np.isnan(preds)
        preds_clean = preds[mask]
        labels_clean = labels[mask]

        if preds_clean.size == 0:
            print(f"[R-GCN USER-CHURN] Epoch {epoch} | No valid predictions.")
            continue

        auc = roc_auc_score(labels_clean, preds_clean)

        print(f"[R-GCN USER-CHURN] Epoch {epoch} | Loss={loss.item():.4f} | AUROC={auc:.4f}")

        report["epochs"].append({
            "epoch": epoch,
            "loss": float(loss.item()),
            "auroc": float(auc),
            "num_samples": int(labels_clean.shape[0])
        })

    # ---------------------------------------------------------
    # Final metrics
    # ---------------------------------------------------------
    if len(report["epochs"]) > 0:
        report["final"] = {
            "best_auroc": float(max(e["auroc"] for e in report["epochs"]))
        }

    report["runtime_seconds"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nR-GCN report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_rgcn_user_churn()
