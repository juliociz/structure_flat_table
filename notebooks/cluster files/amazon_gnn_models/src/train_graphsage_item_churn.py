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
# PATH CONFIGURATION
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_DIR = os.path.dirname(MODEL_DIR)

GRAPH_PATH = os.path.join(MODEL_DIR, "results", "hetero_amazon.pt")
REPORT_DIR = os.path.join(MODEL_DIR, "logs")

os.makedirs(REPORT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(REPORT_DIR, "graphsage_item_churn_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------
# Feature Encoder
# ---------------------------------------------------------
class HeteroFeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_lin = nn.Linear(6, 128)     #  FIXED
        self.product_lin = nn.Linear(8, 128)  #  FIXED
        self.review_lin = nn.Linear(5, 128)

    def forward(self, x_dict):
        return {
            "user": self.user_lin(x_dict["user"]),
            "product": self.product_lin(x_dict["product"]),
            "review": self.review_lin(x_dict["review"]),
        }


# ---------------------------------------------------------
# GraphSAGE Backbone
# ---------------------------------------------------------
class GraphSAGEBase(nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.conv3(x, edge_index).relu()
        x = self.lin(x)
        return x


# ---------------------------------------------------------
# TRAIN FUNCTION
# ---------------------------------------------------------
def train_graphsage_item_churn():
    start = time.time()

    report = {
        "meta": {
            "model_name": "graphsage_item_churn",
            "timestamp": int(time.time()),
            "device": str(device),
            "framework": "PyTorch Geometric"
        },
        "config": {},
        "dataset": {},
        "splits": {},
        "training": {"epochs": []},
        "evaluation": {"val": {}, "test": {}},
        "diagnostics": {},
        "runtime": {}
    }

    report["config"] = {
        "model": "GraphSAGE",
        "task": "item_churn",
        "hidden_dim": 128,
        "num_layers": 3,
        "epochs": 15,
        "learning_rate": 5e-4,
        "batch_size": 2048,
        "num_neighbors": [15, 10],
    }

    print("Loading graph...")
    data = torch.load(GRAPH_PATH, map_location=device)
    data = data.to(device)

    #  NO SUBGRAPH FILTERING ANYMORE
    sub = data

    report["dataset"] = {
        "num_users": int(sub["user"].x.size(0)),
        "num_items": int(sub["product"].x.size(0)),
        "num_reviews": int(sub["review"].x.size(0)),
    }
    # SPLIT sizes
    report["splits"] = {
        "train_size": int(sub["product"].train_mask.sum()),
        "val_size": int(sub["product"].val_mask.sum()),
        "test_size": int(sub["product"].test_mask.sum()),
    }

    # LABEL distribution (VERY important for churn)
    y_full = sub["product"].y.cpu().numpy()

    report["dataset"]["label_distribution"] = {
        "mean": float(y_full.mean()),
        "counts": {
            "0": int((y_full == 0).sum()),
            "1": int((y_full == 1).sum())
        }
    }

    # ---------------------------------------------------------
    # NORMALIZATION (NO LEAKAGE)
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

        mean = x[idx].mean(dim=0, keepdim=True)
        std = x[idx].std(dim=0, keepdim=True) + 1e-6

        sub[ntype].x = (x - mean) / std

    print("Normalization done.")

    # ---------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------
    encoder = HeteroFeatureEncoder().to(device)
    base_model = GraphSAGEBase(hidden_channels=128, out_channels=1)
    model = to_hetero(base_model, sub.metadata(), aggr="mean").to(device)
    
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(model.parameters()),
        lr=5e-4,
        weight_decay=1e-5
    )

    # Compute class imbalance weight
    y_train = sub["product"].y[sub["product"].train_mask].float()
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print("Pos weight:", float(pos_weight))

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ---------------------------------------------------------
    # DATA LOADERS (STRICT SPLIT)
    # ---------------------------------------------------------
    train_loader = NeighborLoader(
        sub,
        num_neighbors=[15, 10],   #  back to stable
        batch_size=2048,          #  back to stable
        input_nodes=("product", sub["product"].train_mask),
    )
    
    val_loader = NeighborLoader(
        sub,
        num_neighbors=[15, 10],   #  back to stable
        batch_size=2048,          #  back to stable
        input_nodes=("product", sub["product"].val_mask),
    )

    print("Training GraphSAGE (ITEM-CHURN)...")

    best_val_auc = 0.0
    best_epoch = 0

    for epoch in range(1, report["config"]["epochs"] + 1):

        # =============================
        # TRAIN
        # =============================
        model.train()
        encoder.train()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            x_dict = encoder(batch.x_dict)
            out_dict = model(x_dict, batch.edge_index_dict)

            logits = out_dict["product"].view(-1)
            y = batch["product"].y.float()

            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * y.size(0)

            preds = torch.sigmoid(logits).detach().cpu().numpy()
            labels = y.detach().cpu().numpy()

            all_preds.append(preds)
            all_labels.append(labels)

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        train_auc = roc_auc_score(all_labels, all_preds)
        avg_loss = total_loss / all_labels.shape[0]

        # =============================
        # VALIDATION
        # =============================
        model.eval()
        encoder.eval()

        val_preds = []
        val_labels = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)

                x_dict = encoder(batch.x_dict)
                out_dict = model(x_dict, batch.edge_index_dict)

                logits = out_dict["product"].view(-1)
                y = batch["product"].y.float()

                preds = torch.sigmoid(logits).cpu().numpy()
                labels = y.cpu().numpy()

                val_preds.append(preds)
                val_labels.append(labels)

        val_preds = np.concatenate(val_preds)
        val_labels = np.concatenate(val_labels)

        val_auc = roc_auc_score(val_labels, val_preds)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
        print(
            f"[Epoch {epoch}] "
            f"Loss={avg_loss:.4f} | "
            f"Train AUC={train_auc:.4f} | "
            f"Val AUC={val_auc:.4f}"
        )

        report["training"]["epochs"].append({
            "epoch": epoch,
            "loss": float(avg_loss),
            "train_auroc": float(train_auc),
            "val_auroc": float(val_auc)
        })

    # ---------------------------------------------------------
    # TEST EVALUATION
    # ---------------------------------------------------------
    test_loader = NeighborLoader(
        sub,
        num_neighbors=[15, 10],
        batch_size=2048,
        input_nodes=("product", sub["product"].test_mask),
    )

    model.eval()
    encoder.eval()

    test_preds = []
    test_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            x_dict = encoder(batch.x_dict)
            out_dict = model(x_dict, batch.edge_index_dict)

            logits = out_dict["product"].view(-1)
            y = batch["product"].y.float()

            preds = torch.sigmoid(logits).cpu().numpy()
            labels = y.cpu().numpy()

            test_preds.append(preds)
            test_labels.append(labels)

    test_preds = np.concatenate(test_preds)
    test_labels = np.concatenate(test_labels)

    test_auc = roc_auc_score(test_labels, test_preds)

    # SAVE FINAL METRICS
    report["evaluation"]["val"] = {
        "best_auroc": float(best_val_auc),
        "best_epoch": int(best_epoch)
    }

    report["evaluation"]["test"] = {
        "auroc": float(test_auc),
        "num_samples": int(test_labels.shape[0])
    }

    # ---------------------------------------------------------
    # DIAGNOSTICS (VERY USEFUL)
    # ---------------------------------------------------------
    report["diagnostics"] = {
        "prediction_stats": {
            "mean": float(test_preds.mean()),
            "std": float(test_preds.std()),
            "min": float(test_preds.min()),
            "max": float(test_preds.max())
        }
    }

    # ---------------------------------------------------------
    # RUNTIME
    # ---------------------------------------------------------
    report["runtime"] = {
        "total_seconds": round(time.time() - start, 2)
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nGraphSAGE report saved to {REPORT_PATH}")
    print("Training completed.")


if __name__ == "__main__":
    train_graphsage_item_churn()
