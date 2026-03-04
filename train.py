"""
train.py
========
End-to-end training pipeline for GNN Gene–Disease link prediction.

Usage:
    python train.py

Outputs (saved to models/):
    - best_model.pt        ← model weights
    - graph_meta.json      ← node mappings
    - training_curves.png  ← loss/metric plots
"""

import os
import time
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix
)
from tqdm import tqdm

from data_utils import GeneDiseaseGraph, set_seed
from models.gnn_model import GNNLinkPrediction

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
CONFIG = {
    "data_path":       "data/gene_disease.csv",
    "save_dir":        "models",
    "seed":            42,
    # Model
    "emb_dim":         64,
    "hidden_channels": 128,
    "out_channels":    64,
    "num_layers":      3,
    "dropout":         0.3,
    # Training
    "epochs":          200,
    "lr":              1e-3,
    "weight_decay":    1e-4,
    "patience":        20,            # early stopping patience
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────────
def train_one_epoch(model, optimizer, train_data):
    model.train()
    optimizer.zero_grad()

    node_ids   = train_data.node_ids.to(DEVICE)
    edge_index = train_data.edge_index.to(DEVICE)
    edge_label_index = train_data.edge_label_index.to(DEVICE)
    edge_label       = train_data.edge_label.float().to(DEVICE)

    out  = model(node_ids, edge_index, edge_label_index)
    loss = F.binary_cross_entropy_with_logits(out, edge_label)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, threshold: float = 0.5):
    model.eval()

    node_ids         = data.node_ids.to(DEVICE)
    edge_index       = data.edge_index.to(DEVICE)
    edge_label_index = data.edge_label_index.to(DEVICE)
    edge_label       = data.edge_label.float().cpu().numpy()

    logits = model(node_ids, edge_index, edge_label_index).cpu()
    probs  = torch.sigmoid(logits).numpy()
    preds  = (probs >= threshold).astype(int)

    return {
        "loss":      F.binary_cross_entropy_with_logits(
                         torch.tensor(logits.numpy()),
                         torch.tensor(edge_label)
                     ).item(),
        "accuracy":  accuracy_score(edge_label, preds),
        "f1":        f1_score(edge_label, preds, zero_division=0),
        "precision": precision_score(edge_label, preds, zero_division=0),
        "recall":    recall_score(edge_label, preds, zero_division=0),
        "roc_auc":   roc_auc_score(edge_label, probs),
        "probs":     probs,
        "preds":     preds,
        "labels":    edge_label,
    }


# ─────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────
def plot_curves(history: dict, save_path: str):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("GNN Gene–Disease Prediction — Training Curves", fontsize=15, fontweight="bold")

    metrics = [
        ("train_loss", "val_loss",   "Loss",     "Loss"),
        ("val_acc",    None,         "Accuracy", "Accuracy"),
        ("val_f1",     None,         "F1 Score", "F1"),
        ("val_auc",    None,         "ROC-AUC",  "AUC"),
    ]

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]

    for ax, (m1, m2, title, ylabel), c in zip(axes.flat, metrics, colors):
        epochs_range = range(1, len(history[m1]) + 1)
        ax.plot(epochs_range, history[m1], label=m1.replace("_", " ").title(),
                color=c, linewidth=2)
        if m2 and m2 in history:
            ax.plot(epochs_range, history[m2], label=m2.replace("_", " ").title(),
                    color=c, linewidth=2, linestyle="--", alpha=0.7)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Training curves saved → {save_path}")


def plot_confusion_matrix(labels, preds, save_path: str):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Link", "Link"],
                yticklabels=["No Link", "Link"], ax=ax)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion matrix saved → {save_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    set_seed(CONFIG["seed"])
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    print("=" * 60)
    print("  GNN Gene–Disease Link Prediction")
    print(f"  Device : {DEVICE}")
    print("=" * 60)

    # ── 1. Build graph ────────────────────────
    builder = GeneDiseaseGraph(CONFIG["data_path"])
    train_data, val_data, test_data = builder.build(CONFIG["save_dir"])

    num_nodes = builder.data.num_nodes
    print(f"\n[INFO] Total nodes: {num_nodes}")

    # ── 2. Initialise model ───────────────────
    model = GNNLinkPrediction(
        num_nodes       = num_nodes,
        in_channels     = CONFIG["emb_dim"],
        hidden_channels = CONFIG["hidden_channels"],
        out_channels    = CONFIG["out_channels"],
        num_layers      = CONFIG["num_layers"],
        dropout         = CONFIG["dropout"],
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Trainable parameters: {total_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10,
    )

    # ── 3. Training loop ──────────────────────
    history = {
        "train_loss": [], "val_loss": [],
        "val_acc": [], "val_f1": [], "val_auc": []
    }

    best_val_auc  = 0.0
    patience_ctr  = 0
    best_epoch    = 0

    print(f"\n[INFO] Starting training for {CONFIG['epochs']} epochs …\n")
    for epoch in tqdm(range(1, CONFIG["epochs"] + 1), desc="Training"):

        train_loss = train_one_epoch(model, optimizer, train_data)
        val_metrics = evaluate(model, val_data)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["roc_auc"])

        scheduler.step(val_metrics["roc_auc"])

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            best_epoch   = epoch
            patience_ctr = 0
            torch.save(model.state_dict(),
                       os.path.join(CONFIG["save_dir"], "best_model.pt"))
        else:
            patience_ctr += 1

        if epoch % 20 == 0:
            tqdm.write(
                f"Epoch {epoch:4d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val AUC: {val_metrics['roc_auc']:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f}"
            )

        if patience_ctr >= CONFIG["patience"]:
            print(f"\n[INFO] Early stopping at epoch {epoch}. "
                  f"Best epoch: {best_epoch}")
            break

    # ── 4. Final Evaluation ───────────────────
    print("\n" + "=" * 60)
    print("  Loading best model for final test evaluation …")
    model.load_state_dict(
        torch.load(os.path.join(CONFIG["save_dir"], "best_model.pt"),
                   map_location=DEVICE)
    )
    test_metrics = evaluate(model, test_data)

    print("\n  ╔══════════════════════════════╗")
    print("  ║   FINAL TEST SET METRICS     ║")
    print("  ╠══════════════════════════════╣")
    print(f"  ║  Accuracy  : {test_metrics['accuracy']:.4f}            ║")
    print(f"  ║  F1 Score  : {test_metrics['f1']:.4f}            ║")
    print(f"  ║  Precision : {test_metrics['precision']:.4f}            ║")
    print(f"  ║  Recall    : {test_metrics['recall']:.4f}            ║")
    print(f"  ║  ROC-AUC   : {test_metrics['roc_auc']:.4f}            ║")
    print("  ╚══════════════════════════════╝\n")

    # ── 5. Save artefacts ──────────────────────
    plot_curves(history,
                os.path.join(CONFIG["save_dir"], "training_curves.png"))
    plot_confusion_matrix(
        test_metrics["labels"], test_metrics["preds"],
        os.path.join(CONFIG["save_dir"], "confusion_matrix.png")
    )

    # Save config + results
    results = {
        "config":       CONFIG,
        "best_epoch":   best_epoch,
        "test_metrics": {k: float(v) if isinstance(v, (float, np.floating))
                         else v
                         for k, v in test_metrics.items()
                         if k not in ("probs", "preds", "labels")},
    }
    with open(os.path.join(CONFIG["save_dir"], "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"[INFO] All artefacts saved to '{CONFIG['save_dir']}/'")
    print("[DONE] Training complete! ✓")


if __name__ == "__main__":
    main()
