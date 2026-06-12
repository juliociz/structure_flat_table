import os
import json
import time
import torch
from torch import nn
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.loader import NeighborLoader
from sklearn.metrics import roc_auc_score
import numpy as np

GRAPH_PATH = "./graph/hetero_amazon.pt"
REPORT_DIR = "./reports"
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(REPORT_DIR, "graphsage_user_churn_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# Subgraph filtering (temporal window + top-k reviews per user)
# ---------------------------------------------------------
def filter_subgraph(data, cutoff_ts=1420070400, window_days=90, top_k=10):
    window = window_days * 24 * 3600

    # review.x[:, 4] = unix_timestamp
    ts = data["review"].x[:, 4]
    mask_rev = (ts >= cutoff_ts - window) & (ts <= cutoff_ts + window)
    rev_in_window = mask_rev.nonzero(as_tuple=True)[0]

    if rev_in_window.numel() == 0:
        raise RuntimeError("No reviews found in the selected temporal window.")

    # user -> review edges
    ur = data["user", "wrote", "review"].edge_index.to(device)
    user_ids = ur[0]
    review_ids = ur[1]

    # keep only edges whose review is in the time window
    mask_edges = torch.isin(review_ids, rev_in_window)
    user_ids = user_ids[mask_edges]
    review_ids = review_ids[mask_edges]

    # top-k reviews per user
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

    # review -> product edges, keep products with at least 2 reviews
    rp = data["review", "about", "product"].edge_index.to(device)
    prod_raw = rp[1][torch.isin(rp[0], final_reviews)]
    unique_prods, counts = torch.unique(prod_raw, return_counts=True)
    prod_idx = unique_prods[counts >= 2]

    # users that wrote at least one of the selected reviews
    user_idx = ur[0][torch.isin(ur[1], final_reviews)].unique()

    # build subgraph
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
# Per-node-type encoders (project raw features to a common 64-dim space)
# ---------------------------------------------------------
class HeteroFeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # user features: 3 -> 64
        self.user_lin = nn.Linear(3, 64)
        # product features: 5 -> 64
        self.product_lin = nn.Linear(5, 64)
        # review features: 5 -> 64
        self.review_lin = nn.Linear(5, 64)

    def forward(self, x_dict):
        return {
            "user": self.user_lin(x_dict["user"]),
            "product": self.product_lin(x_dict["product"]),
            "review": self.review_lin(x_dict["review"]),
        }


# ---------------------------------------------------------
# Base GraphSAGE (homogeneous) to be lifted to hetero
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
# Training GraphSAGE on user-churn (heterogeneous, sampled)
# ---------------------------------------------------------
def train_graphsage_user_churn():
    start = time.time()
    report = {"epochs": []}

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False)
    data = data.to(device)

    # build temporal + top-k subgraph
    sub = filter_subgraph(data, window_days=90, top_k=10)

    # clean NaNs and normalize features per node type
    for ntype in ["user", "product", "review"]:
        x = sub[ntype].x.float()
        x = torch.nan_to_num(x, nan=0.0)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        sub[ntype].x = (x - mean) / std

    # encoder + hetero GraphSAGE
    encoder = HeteroFeatureEncoder().to(device)
    base_model = GraphSAGEBase(hidden_channels=64, out_channels=1)
    model = to_hetero(base_model, sub.metadata(), aggr="mean").to(device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(model.parameters()),
        lr=5e-4
    )
    criterion = nn.BCEWithLogitsLoss()

    # NeighborLoader sampling on user nodes
    loader = NeighborLoader(
        sub,
        num_neighbors=[10, 10],
        batch_size=2048,
        input_nodes=("user", None)
    )

    print("Training GraphSAGE (USER-CHURN, sampled)...")
    for epoch in range(1, 6):
        model.train()
        encoder.train()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in loader:
            batch = batch.to(device)

            optimizer.zero_grad()

            # encode batch features per node type (3/5 dims -> 64 dims)
            x_dict = encoder(batch.x_dict)

            # hetero GraphSAGE forward
            out_dict = model(x_dict, batch.edge_index_dict)
            logits_user = out_dict["user"].squeeze()

            # user churn labels
            y = batch["user"].y.float()

            # loss + backward
            loss = criterion(logits_user, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)

            # collect predictions for AUROC
            preds = torch.sigmoid(logits_user).detach().cpu().numpy()
            labels = y.detach().cpu().numpy()

            mask = ~np.isnan(preds)
            preds_clean = preds[mask]
            labels_clean = labels[mask]

            if preds_clean.size > 0:
                all_preds.append(preds_clean)
                all_labels.append(labels_clean)

        if len(all_preds) == 0:
            print(f"[GraphSAGE USER-CHURN] Epoch {epoch} | No valid predictions.")
            continue

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        auc = roc_auc_score(all_labels, all_preds)
        avg_loss = total_loss / all_labels.shape[0]

        print(f"[GraphSAGE USER-CHURN] Epoch {epoch} | Loss={avg_loss:.4f} | AUROC={auc:.4f}")

        report["epochs"].append({
            "epoch": epoch,
            "loss": float(avg_loss),
            "auroc": float(auc),
            "num_samples": int(all_labels.shape[0])
        })

    report["runtime_seconds"] = round(time.time() - start, 2)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nGraphSAGE report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_graphsage_user_churn()
