"""
models/hybrid.py — The full BiRNN-GCN Hybrid Model
Wires Layer 2 (SpatialGCN) + Layer 3 (BiRNN) into a single nn.Module.

Forward pass:
    graph_data  (PyG Data)             → SpatialGCN → node embeddings
    sensor_seq  [N, T, sensor_dim]     ─┐
                                        ├─► BiRNN → predictions + anomaly scores
    gcn_emb     [N, gcn_dim]           ─┘
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Data

from kavram.defender.config import Config
from kavram.defender.models.gcn import SpatialGCN
from kavram.defender.models.birnn import BiRNN


class FacilityHybridModel(nn.Module):
    """
    End-to-end hybrid model for facility management.

    Outputs:
        predictions    [N, pred_horizon]  — future sensor value forecasts
        anomaly_scores [N, 1]             — [0,1] anomaly probability per node
        gcn_embeddings [N, gcn_out]       — spatial embeddings (for viz / agent)
    """

    def __init__(self, cfg: Config, sensor_dim: int = 8):
        super().__init__()
        self.cfg = cfg

        self.gcn = SpatialGCN(cfg.gcn)

        self.birnn = BiRNN(
            birnn_cfg=cfg.birnn,
            sensor_dim=sensor_dim,
            gcn_dim=cfg.gcn.out_channels,
        )

    def forward(self,
                graph_data: Data,
                sensor_seq: torch.Tensor,      # [N, T, sensor_dim]
                ) -> dict[str, torch.Tensor]:

        # ── Step 1: Encode spatial structure ──────────────────────────────────
        gcn_emb = self.gcn(graph_data.x, graph_data.edge_index)  # [N, gcn_out]

        # ── Step 2: Temporal + spatial fusion ─────────────────────────────────
        outputs = self.birnn(sensor_seq, gcn_emb)

        outputs["gcn_embeddings"] = gcn_emb
        return outputs

    @torch.no_grad()
    def infer(self,
              graph_data: Data,
              sensor_seq: torch.Tensor,
              device: str = "cpu") -> dict[str, torch.Tensor]:
        """Single-call inference — moves data to device, returns CPU tensors."""
        self.eval()
        graph_data = graph_data.to(device)
        sensor_seq = sensor_seq.to(device)
        self.to(device)
        out = self.forward(graph_data, sensor_seq)
        return {k: v.cpu() for k, v in out.items()}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
