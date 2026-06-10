import os
import json
import time
import torch
from torch import nn
from torch_geometric.nn import SAGEConv, to_hetero
from sklearn.metrics import roc_auc_score
import numpy as np

GRAPH_PATH = "./graph/hetero_amazon.pt"
REPORT_DIR = "./reports"
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(REPORT_DIR, "graphsage_user_churn_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# Subgraph filtering (temporal window + top-k reviews/user)
# ---------------------------------------------------------
def filter_subgraph(data, cutoff_ts=1420070400, window_days=90, top_k=10):
    window = window_days * 24 * 3600

    ts = data["review"].x[:, 4]  # unix_timestamp at index 4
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

    print("Subgraph sizes (GraphSAGE subgraph):")
    print(" users:", sub["user"].x.size(0))
    print(" reviews:", sub["review"].x.size(0))
    print(" products:", sub["product"].x.size(0))

    return sub


# ---------------------------------------------------------
# Base GraphSAGE (solo convoluciones, sin activaciones ni lin)
# ---------------------------------------------------------
class GraphSAGEBase(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return x


# ---------------------------------------------------------
# Training GraphSAGE on user-churn (heterogeneous, full-batch)
# ---------------------------------------------------------
def train_graphsage_user_churn():
    start = time.time()
    report = {"epochs": []}

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False)
    data = data.to(device)

    sub = filter_subgraph(data, window_days=90, top_k=10)
    sub = sub.to(device)

    # Clean NaNs and normalize features
    for ntype in ["user", "product", "review"]:
        x = sub[ntype].x.float()
        x = torch.nan_to_num(x, nan=0.0)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        sub[ntype].x = (x - mean) / std

    # Input dimension: max over node types
    in_channels = max(
        sub["user"].x.size(1),
        sub["product"].x.size(1),
        sub["review"].x.size(1),
    )

    hidden_channels = 64
    out_channels = 1

    # Modelo base: solo embeddings
    base_model = GraphSAGEBase(in_channels, hidden_channels)
    model = to_hetero(base_model, sub.metadata(), aggr="mean").to(device)

    # Capa de salida SOLO para usuarios
    user_lin = nn.Linear(hidden_channels, out_channels).to(device)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(user_lin.parameters()),
        lr=5e-4
    )
    criterion = nn.BCEWithLogitsLoss()

    print("Training GraphSAGE (USER-CHURN, full-batch)...")
    for epoch in range(1, 6):
        model.train()
        user_lin.train()

        optimizer.zero_grad()

        # Forward sobre TODO el subgrafo
        out_dict = model(sub.x_dict, sub.edge_index_dict)
        user_emb = out_dict["user"]  # [num_users, hidden_channels]

        logits_user = user_lin(user_emb).squeeze(-1)
        y = sub["user"].y.float()

        loss = criterion(logits_user, y)
        loss.backward()
        optimizer.step()

        preds = torch.sigmoid(logits_user).detach().cpu().numpy()
        labels = y.detach().cpu().numpy()

        mask = ~np.isnan(preds)
        preds_clean = preds[mask]
        labels_clean = labels[mask]

        if preds_clean.size == 0:
            print(f"[GraphSAGE USER-CHURN] Epoch {epoch} | No valid predictions.")
            continue

        auc = roc_auc_score(labels_clean, preds_clean)
        avg_loss = loss.item()

        print(f"[GraphSAGE USER-CHURN] Epoch {epoch} | Loss={avg_loss:.4f} | AUROC={auc:.4f}")

        report["epochs"].append({
            "epoch": epoch,
            "loss": float(avg_loss),
            "auroc": float(auc),
            "num_samples": int(labels_clean.shape[0])
        })

    report["runtime_seconds"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nGraphSAGE report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_graphsage_user_churn()
