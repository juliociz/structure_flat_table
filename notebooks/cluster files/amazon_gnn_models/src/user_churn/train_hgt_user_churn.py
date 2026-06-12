import os
import json
import time
import torch
from torch import nn
from torch_geometric.nn import HGTConv, to_hetero
from torch_geometric.loader import NeighborLoader
from sklearn.metrics import roc_auc_score
import numpy as np

GRAPH_PATH = "./graph/hetero_amazon.pt"
REPORT_DIR = "./reports"
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(REPORT_DIR, "hgt_user_churn_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# Subgraph filtering (temporal window + top-k reviews/user)
# ---------------------------------------------------------
def filter_subgraph(data, cutoff_ts=1420070400, window_days=90, top_k=10):
    """
    Build a temporal subgraph around reviews in a window and
    keep at most top_k reviews per user.
    """
    window = window_days * 24 * 3600

    ts = data["review"].x[:, 4]  # unix_timestamp at index 4
    mask_rev = (ts >= cutoff_ts - window) & (ts <= cutoff_ts + window)
    rev_in_window = mask_rev.nonzero(as_tuple=True)[0]

    if rev_in_window.numel() == 0:
        raise RuntimeError("No reviews found in the selected temporal window.")

    # user -> review edges
    ur = data["user", "wrote", "review"].edge_index.to(device)
    user_ids = ur[0]
    review_ids = ur[1]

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

    # review -> product edges
    rp = data["review", "about", "product"].edge_index.to(device)
    prod_raw = rp[1][torch.isin(rp[0], final_reviews)]
    unique_prods, counts = torch.unique(prod_raw, return_counts=True)
    prod_idx = unique_prods[counts >= 2]

    # users connected to selected reviews
    user_idx = ur[0][torch.isin(ur[1], final_reviews)].unique()

    # build subgraph
    sub = data.subgraph({
        "user": user_idx,
        "review": final_reviews,
        "product": prod_idx
    })

    print("Subgraph sizes (HGT):")
    print(" users:", sub["user"].x.size(0))
    print(" reviews:", sub["review"].x.size(0))
    print(" products:", sub["product"].x.size(0))

    return sub


# ---------------------------------------------------------
# Per-type encoders (3→64, 5→64, 5→64)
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
# Base HGT (homogeneous) to be lifted to hetero
# ---------------------------------------------------------
class HGTBase(nn.Module):
    def __init__(self, hidden_channels, out_channels, num_heads=4, metadata=None):
        super().__init__()
        self.conv1 = HGTConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            metadata=metadata,
            heads=num_heads
        )
        self.conv2 = HGTConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            metadata=metadata,
            heads=num_heads
        )
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.lin_dict = nn.ModuleDict({
            ntype: nn.Linear(hidden_channels, out_channels)
            for ntype in (metadata[0] if metadata is not None else [])
        })

    # edge_index is actually edge_index_dict for hetero
    def forward(self, x, edge_index, edge_type=None):
        x = self.conv1(x, edge_index)
        x = {k: v.relu() for k, v in x.items()}

        x = self.conv2(x, edge_index)
        x = {k: v.relu() for k, v in x.items()}

        out_dict = {
            ntype: self.lin_dict[ntype](x_ntype)
            for ntype, x_ntype in x.items()
        }
        return out_dict


# ---------------------------------------------------------
# Training HGT for USER-CHURN
# ---------------------------------------------------------
def train_hgt_user_churn():
    start = time.time()
    report = {"epochs": []}

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device, weights_only=False).to(device)

    sub = filter_subgraph(data, window_days=90, top_k=10)

    # Normalize features per node type
    for ntype in ["user", "product", "review"]:
        x = sub[ntype].x.float()
        x = torch.nan_to_num(x, nan=0.0)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        sub[ntype].x = (x - mean) / std

    # Encoder + hetero HGT
    encoder = HeteroFeatureEncoder().to(device)

    # HGT needs metadata; we pass it directly
    base_model = HGTBase(hidden_channels=64, out_channels=1, metadata=sub.metadata())
    model = base_model.to(device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(model.parameters()),
        lr=5e-4
    )
    criterion = nn.BCEWithLogitsLoss()

    # Sampling loader
    loader = NeighborLoader(
        sub,
        num_neighbors=[10, 10],
        batch_size=1024,
        input_nodes=("user", None)
    )

    print("Training HGT (USER-CHURN)...")
    for epoch in range(1, 6):
        model.train()
        encoder.train()

        total_loss = 0.0
        all_preds, all_labels = [], []

        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            # Encode features
            x_dict = encoder(batch.x_dict)

            # HGT forward (edge_index_dict only; no edge_type_dict in NeighborLoader)
            out_dict = model(x_dict, batch.edge_index_dict, None)
            logits_user = out_dict["user"].squeeze()

            y = batch["user"].y.float()

            loss = criterion(logits_user, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)

            preds = torch.sigmoid(logits_user).detach().cpu().numpy()
            labels = y.detach().cpu().numpy()

            mask = ~np.isnan(preds)
            preds_clean = preds[mask]
            labels_clean = labels[mask]

            if preds_clean.size > 0:
                all_preds.append(preds_clean)
                all_labels.append(labels_clean)

        if not all_preds:
            print(f"[HGT USER-CHURN] Epoch {epoch} | No valid predictions.")
            continue

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        auc = roc_auc_score(all_labels, all_preds)
        avg_loss = total_loss / all_labels.shape[0]

        print(f"[HGT USER-CHURN] Epoch {epoch} | Loss={avg_loss:.4f} | AUROC={auc:.4f}")

        report["epochs"].append({
            "epoch": epoch,
            "loss": float(avg_loss),
            "auroc": float(auc),
            "num_samples": int(all_labels.shape[0])
        })

    report["runtime_seconds"] = round(time.time() - start, 2)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nHGT report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_hgt_user_churn()
