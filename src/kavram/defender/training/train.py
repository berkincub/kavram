"""
training/train.py — BiRNN-GCN Training Loop
============================================
Trains FacilityHybridModel on sliding-window sensor data for binary
anomaly detection (BCELoss).

Key design
----------
The model's forward pass expects:
    graph_data : PyG Data  — one graph shared across all windows
    sensor_seq : [N, T, 8] — N nodes, T=24 time steps, 8 channels

Each DataLoader batch contains B windows of shape [B, 24, 8].
Strategy: treat each window in the batch as an *independent* "node"
by constructing a tiny star graph of size B on the fly (no edges
between unrelated windows).  The GCN then returns a [B, gcn_out]
spatial embedding which is fused with the sensor sequence — exactly
what BiRNN.SensorFusion expects.

Run:
    python training/train.py
    python training/train.py --epochs 40 --lr 3e-4 --batch 32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn

# ── Make sure the project root and package are on sys.path ────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ROOT))

from config import Config, MODEL_DIR
from data.dataset import build_dataloaders
from data.bim_extractor import BIMExtractor
from models.hybrid import FacilityHybridModel


# ── Helper: build a minimal batch-graph ────────────────────────────────────────

def _make_batch_graph(batch_size: int, gcn_in_channels: int,
                      device: torch.device):
    """
    Returns a PyG-compatible Data-like object with:
        x          : [B, gcn_in_channels]  — random node features
        edge_index : [2, 0]               — no edges (isolated nodes)

    Each sample in the batch acts as its own "node".  The GCN will still
    return meaningful [B, gcn_out] embeddings via its linear layers even
    without edges.
    """
    from torch_geometric.data import Data
    x = torch.zeros(batch_size, gcn_in_channels, device=device)
    edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
    return Data(x=x, edge_index=edge_index, num_nodes=batch_size)


# ── Training epoch ─────────────────────────────────────────────────────────────

def _run_epoch(model: FacilityHybridModel,
               loader,
               criterion: nn.Module,
               optimizer: torch.optim.Optimizer | None,
               device: torch.device,
               gcn_in: int,
               train: bool) -> float:
    """Run one full pass over `loader`.  Returns mean loss."""
    model.train(train)
    total_loss = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        desc = "Train" if train else "Val"
        for X, y in tqdm(loader, desc=f"  {desc}", unit="batch",
                         leave=False, ncols=80,
                         bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"):
            # X : [B, 24, 8],  y : [B, 1]
            X = X.to(device)
            y = y.to(device)

            B = X.shape[0]
            graph = _make_batch_graph(B, gcn_in, device)

            outputs = model(graph, X)                       # forward
            loss    = criterion(outputs["anomaly_scores"], y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


# ── Main training driver ───────────────────────────────────────────────────────

def train(
    epochs:     int   = 20,
    lr:         float = 0.0001,
    batch_size: int   = 64,
    device_str: str   = "auto",
    csv_path:   str | Path | None = None,
    stride:     int   = 2,
):
    # ── Device ────────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"\n{'='*56}")
    print(f"  Device : {device}")

    # ── Config & model ────────────────────────────────────────────────────────
    cfg   = Config()
    model = FacilityHybridModel(cfg, sensor_dim=8).to(device)
    print(f"  Params : {model.count_parameters():,}")

    # ── Graph (hospital IFC or mock fallback) ─────────────────────────────────
    extractor  = BIMExtractor(cfg.bim)
    ifc_path   = Path(cfg.bim.ifc_path)

    if ifc_path.exists():
        print(f"  Graph  : loading from IFC  →  {ifc_path.name}")
        graph_data = extractor.load(str(ifc_path))
    else:
        print("  Graph  : IFC not found — using MOCK graph (270 nodes)")
        graph_data = extractor.load_mock(num_nodes=270, num_edges=1840)

    # (graph_data is NOT used batch-wise here; batch graphs are built on-the-fly)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    print(f"{'='*56}")
    train_loader, val_loader = build_dataloaders(
        csv_path=ROOT / "outputs" / "combined_sensors.csv",
        batch_size=batch_size,
        num_workers=0,
    )

    # ── Optimizer & loss ──────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    class WeightedBCELoss(nn.Module):
        def __init__(self, pos_weight=50.0):
            super().__init__()
            self.pos_weight = pos_weight
            self.bce = nn.BCELoss(reduction='none')

        def forward(self, preds, targets):
            loss = self.bce(preds, targets)
            w = torch.where(targets == 1.0, torch.tensor(self.pos_weight, device=preds.device), torch.tensor(1.0, device=preds.device))
            return (loss * w).mean()

    criterion = WeightedBCELoss(pos_weight=50.0)

    # Mild learning-rate warmup/decay
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )

    gcn_in = cfg.gcn.in_channels   # 64

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    ckpt_dir  = MODEL_DIR          # models/checkpoints/
    ckpt_path = ckpt_dir / "best_model.pt"

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val   = float("inf")
    sep        = "-" * 56

    print(f"\n  Starting training for {epochs} epoch(s)  (lr={lr})")
    print(sep)
    print(f"  {'Epoch':>5}  {'Train Loss':>10}  {'Val Loss':>10}  {'Time':>6}  {'Best':>4}")
    print(sep)

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        tr_loss  = _run_epoch(model, train_loader, criterion,
                              optimizer, device, gcn_in, train=True)
        val_loss = _run_epoch(model, val_loader, criterion,
                              None, device, gcn_in, train=False)
        scheduler.step()

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_loss":    val_loss,
            }, ckpt_path)

        flag = "  *" if is_best else ""
        elapsed_min = (time.time() - epoch_start) / 60
        print(f"  {epoch:>5}  {tr_loss:>10.5f}  {val_loss:>10.5f}  {elapsed_min:>5.1f}m{flag}", flush=True)

    print(sep)
    print(f"  Training complete.  Best val loss: {best_val:.5f}")
    print(f"  Checkpoint saved → {ckpt_path}")
    print(f"{'='*56}\n")


# ── CLI entry-point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the BiRNN-GCN Facility Hybrid Model."
    )
    parser.add_argument("--epochs",  type=int,   default=20,   help="Training epochs")
    parser.add_argument("--lr",      type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--batch",   type=int,   default=128,  help="Batch size")
    parser.add_argument("--device",  type=str,   default="auto",
                        help="Device: auto | cpu | cuda")
    parser.add_argument("--data-csv", type=str,  default=None,
                        help="Path to sensor CSV (default: combined_sensors.csv)")
    parser.add_argument("--stride",  type=int,   default=2,
                        help="Sliding window stride (default: 2)")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch,
        device_str=args.device,
        csv_path=args.data_csv,
        stride=args.stride,
    )
