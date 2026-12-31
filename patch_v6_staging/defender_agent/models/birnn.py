"""
models/birnn.py — Layer 3: Causal Temporal RNN
Processes sensor time-series with strict causality (past context only) 
to ensure mathematical validity for zero-latency streaming.

Input pipeline:
    Sensor stream [N_nodes, T, sensor_features]
    ──► fused with GCN embeddings [N_nodes, gcn_dim]
    ──► Causal RNN (bidirectional=False) [N_nodes, T, hidden]
    ──► Prediction head  [N_nodes, pred_horizon]
"""
from __future__ import annotations

import torch
import torch.nn as nn

from kavram.defender.config import BiRNNConfig


class TemperatureScaledSigmoid(nn.Module):
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x / self.temperature)


class SensorFusion(nn.Module):
    """
    Fuses raw sensor features + GCN spatial embedding at each time step.
    Projects to a common dim before BiRNN ingestion.
    """

    def __init__(self, sensor_dim: int, gcn_dim: int, fused_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(sensor_dim + gcn_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.ELU(),
        )

    def forward(self,
                sensor: torch.Tensor,   # [N, T, sensor_dim]
                gcn_emb: torch.Tensor,  # [N, gcn_dim]
                ) -> torch.Tensor:      # [N, T, fused_dim]
        N, T, _ = sensor.shape
        gcn_exp = gcn_emb.unsqueeze(1).expand(N, T, -1)
        return self.proj(torch.cat([sensor, gcn_exp], dim=-1))


class BiRNN(nn.Module):
    """
    Causal GRU / LSTM with attention pooling (Renamed from BiRNN for compatibility).
    Strictly uses bidirectional=False to preserve causality in streaming data.

    Architecture:
        SensorFusion  →  Causal RNN  →  Attention pooling  →  Prediction head

    Args:
        birnn_cfg  : BiRNNConfig
        sensor_dim : raw sensor feature count per node per timestep
        gcn_dim    : GCN embedding dimension (= GCNConfig.out_channels)
    """

    def __init__(self, birnn_cfg: BiRNNConfig,
                 sensor_dim: int = 8,
                 gcn_dim: int = 64):
        super().__init__()
        self.cfg = birnn_cfg

        fused_dim  = birnn_cfg.input_size
        rnn_cls    = nn.GRU if birnn_cfg.rnn_type == "GRU" else nn.LSTM
        hidden_out = birnn_cfg.hidden_size * 2 if birnn_cfg.bidirectional else birnn_cfg.hidden_size

        self.fusion = SensorFusion(sensor_dim, gcn_dim, fused_dim)

        self.rnn = rnn_cls(
            input_size=fused_dim,
            hidden_size=birnn_cfg.hidden_size,
            num_layers=birnn_cfg.num_layers,
            dropout=birnn_cfg.dropout if birnn_cfg.num_layers > 1 else 0.0,
            bidirectional=birnn_cfg.bidirectional,
            batch_first=True,
        )

        # Temporal attention — learns which timestep matters most
        self.attn = nn.Sequential(
            nn.Linear(hidden_out, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # Prediction head
        self.head = nn.Sequential(
            nn.Dropout(birnn_cfg.dropout),
            nn.Linear(hidden_out, 64),
            nn.ELU(),
            nn.Linear(64, birnn_cfg.pred_horizon),
        )

        # Anomaly scoring head (separate)
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_out, 32),
            nn.ELU(),
            nn.Linear(32, 1),
            TemperatureScaledSigmoid(birnn_cfg.temperature),
        )

    def forward(self,
                sensor: torch.Tensor,    # [N, T, sensor_dim]
                gcn_emb: torch.Tensor,   # [N, gcn_dim]
                ) -> dict[str, torch.Tensor]:

        # 1. Fuse spatial context into sensor stream
        fused = self.fusion(sensor, gcn_emb)        # [N, T, fused_dim]

        # 2. Causal RNN — process sequence unidirectionally (past only)
        rnn_out, _ = self.rnn(fused)                # [N, T, hidden]

        # 3. Temporal attention pooling
        attn_w = torch.softmax(self.attn(rnn_out), dim=1)   # [N, T, 1]
        context = (attn_w * rnn_out).sum(dim=1)              # [N, hidden*2]

        # 4. Outputs
        return {
            "predictions":    self.head(context),          # [N, pred_horizon]
            "anomaly_scores": self.anomaly_head(context),  # [N, 1]
            "embeddings":     context,                     # [N, hidden*2] — for agent
        }
