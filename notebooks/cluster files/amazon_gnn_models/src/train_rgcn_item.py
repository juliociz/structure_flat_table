import os
import json
import time
import torch
from torch import nn
from torch_geometric.nn import RGCNConv
from sklearn.metrics import roc_auc_score
import numpy as np
from torch_geometric.loader import NeighborLoader

# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_DIR = os.path.dirname(MODEL_DIR)

GRAPH_PATH = os.path.join(MODEL_DIR, "results", "hetero_amazon.pt")
REPORT_DIR = os.path.join(MODEL_DIR, "logs")

os.makedirs(REPORT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(REPORT_DIR, "rgcn_item_churn_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------
class RGCNModel(nn.Module):
    def __init__(self, user_dim, prod_dim, rev_dim, embed_dim=32):
        super().__init__()

        self.proj_user = nn.Linear(user_dim, embed_dim)
        self.proj_prod = nn.Linear(prod_dim, embed_dim)
        self.proj_rev = nn.Linear(rev_dim, embed_dim)

        self.conv1 = RGCNConv(embed_dim, embed_dim, num_relations=2)
        self.conv2 = RGCNConv(embed_dim, embed_dim, num_relations=2)
        self.lin = nn.Linear(embed_dim, 1)

    def forward(self, data):

        user_x = self.proj_user(data["user"].x)
        prod_x = self.proj_prod(data["product"].x)
        rev_x = self.proj_rev(data["review"].x)

        x = torch.cat([user_x, prod_x, rev_x], dim=0)

        num_users = user_x.size(0)
        num_prods = prod_x.size(0)

        ur = data["user", "wrote", "review"].edge_index
        rp = data["review", "about", "product"].edge_index

        ur_src = ur[0]
        ur_dst = ur[1] + num_users + num_prods

        rp_src = rp[0] + num_users + num_prods
        rp_dst = rp[1] + num_users

        edge_index = torch.cat([
            torch.stack([ur_src, ur_dst]),
            torch.stack([rp_src, rp_dst])
        ], dim=1)

        edge_type = torch.cat([
            torch.zeros(ur.size(1), dtype=torch.long, device=x.device),
            torch.ones(rp.size(1), dtype=torch.long, device=x.device),
        ])

        x = self.conv1(x, edge_index, edge_type).relu()
        x = self.conv2(x, edge_index, edge_type).relu()

        x = self.lin(x)

        return x.squeeze(), num_users


# ---------------------------------------------------------
# TRAIN
# ---------------------------------------------------------
def train_rgcn_item_churn():

    start = time.time()

    report = {
        "meta": {
            "model_name": "rgcn_item_churn",
            "timestamp": int(time.time()),
            "device": str(device),
            "framework": "PyTorch Geometric"
        },
        "config": {
            "model": "RGCN",
            "task": "item_churn",
            "embedding_dim": 32,
            "num_layers": 2,
            "epochs": 15,
            "learning_rate": 5e-4
        },
        "dataset": {},
        "splits": {},
        "training": {"epochs": []},
        "evaluation": {"val": {}, "test": {}},
        "diagnostics": {},
        "runtime": {}
    }

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device)
    data = data.to(device)

    sub = data

    train_loader = NeighborLoader(
        sub,
        num_neighbors={key: [10, 10] for key in sub.edge_types},
        input_nodes=('product', sub['product'].train_mask),
        batch_size=1024,
        shuffle=True
    )

    # ---------------------------------------------------------
    # DATASET INFO
    # ---------------------------------------------------------
    report["dataset"] = {
        "num_users": int(sub["user"].x.size(0)),
        "num_items": int(sub["product"].x.size(0)),
        "num_reviews": int(sub["review"].x.size(0)),
    }

    report["splits"] = {
        "train_size": int(sub["product"].train_mask.sum()),
        "val_size": int(sub["product"].val_mask.sum()),
        "test_size": int(sub["product"].test_mask.sum()),
    }

    y_full = sub["product"].y.float()

    report["dataset"]["label_distribution"] = {
        "mean": float(y_full.mean().item()),
        "counts": {
            "0": int((y_full == 0).sum()),
            "1": int((y_full == 1).sum())
        }
    }

    # ---------------------------------------------------------
    # NORMALIZATION
    # ---------------------------------------------------------
    print("Normalizing (train-only)...")

    train_mask = sub["product"].train_mask

    for ntype in ["user", "product", "review"]:
        x = sub[ntype].x.float()
        x = torch.nan_to_num(x, nan=0.0)

        if ntype == "product":
            idx = train_mask
        else:
            idx = torch.ones(x.size(0), dtype=torch.bool, device=x.device)

        mean = x[idx].mean(0, keepdim=True)
        std = x[idx].std(0, keepdim=True) + 1e-6
        sub[ntype].x = (x - mean) / std

    print("Normalization done.")

    model = RGCNModel(
        sub["user"].x.size(1),
        sub["product"].x.size(1),
        sub["review"].x.size(1),
        embed_dim=32
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = 0.0
    best_epoch = 0

    print("Training R-GCN...")

    for epoch in range(1, report["config"]["epochs"] + 1):

        model.train()
        all_preds = []
        all_labels = []

        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()

            out, num_users = model(batch)

            num_products = batch["product"].x.size(0)
            logits = out[num_users:num_users + num_products]
            y = batch["product"].y.float()

            mask = batch["product"].train_mask

            loss = criterion(logits[mask], y[mask])
            loss.backward()
            optimizer.step()

            all_preds.append(torch.sigmoid(logits[mask]).detach().cpu())
            all_labels.append(y[mask].detach().cpu())

        preds = torch.cat(all_preds).numpy()
        labels = torch.cat(all_labels).numpy()

        train_auc = roc_auc_score(labels, preds)

        # ================= VALIDATION =================
        model.eval()

        with torch.no_grad():
            out, num_users_full = model(sub)

            num_products_full = sub["product"].x.size(0)
            logits = out[num_users_full:num_users_full + num_products_full]

            mask = sub["product"].val_mask
            preds = torch.sigmoid(logits[mask]).cpu().numpy()
            labels = y_full[mask].cpu().numpy()

            val_auc = roc_auc_score(labels, preds)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch

        print(f"[Epoch {epoch}] Loss={loss.item():.4f} | Train AUC={train_auc:.4f} | Val AUC={val_auc:.4f}")

        report["training"]["epochs"].append({
            "epoch": epoch,
            "loss": float(loss.item()),
            "train_auroc": float(train_auc),
            "val_auroc": float(val_auc)
        })

    # ================= TEST =================
    model.eval()

    with torch.no_grad():
        out, num_users_full = model(sub)

        num_products_full = sub["product"].x.size(0)
        logits = out[num_users_full:num_users_full + num_products_full]

        mask = sub["product"].test_mask
        preds = torch.sigmoid(logits[mask]).cpu().numpy()
        labels = y_full[mask].cpu().numpy()

    test_auc = roc_auc_score(labels, preds)

    report["evaluation"]["val"] = {
        "best_auroc": float(best_val_auc),
        "best_epoch": int(best_epoch)
    }

    report["evaluation"]["test"] = {
        "auroc": float(test_auc),
        "num_samples": int(labels.shape[0])
    }

    report["diagnostics"] = {
        "prediction_stats": {
            "mean": float(preds.mean()),
            "std": float(preds.std()),
            "min": float(preds.min()),
            "max": float(preds.max())
        }
    }

    report["runtime"] = {
        "total_seconds": round(time.time() - start, 2)
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nR-GCN ITEM report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_rgcn_item_churn()
