"""
models/gcn.py — Layer 2: Spatial Graph Encoder
Wraps PyTorch Geometric conv layers into a clean Module.
Swap conv_type in config without touching model code.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, ChebConv, BatchNorm
from torch_geometric.data import Data

from kavram.defender.config import GCNConfig


class SpatialGCN(nn.Module):
    """
    Multi-layer GCN that encodes building graph topology into node embeddings.

    Input:  Data.x  [N, in_channels]   — node features from BIMExtractor
            Data.edge_index [2, E]
    Output: Tensor  [N, out_channels]  — spatial embeddings → fed to BiRNN
    """

    _CONV_REGISTRY = {
        "GCNConv":  GCNConv,
        "GATConv":  GATConv,
        "ChebConv": ChebConv,
    }

    def __init__(self, gcn_cfg: GCNConfig):
        super().__init__()
        self.cfg = gcn_cfg

        conv_cls = self._CONV_REGISTRY.get(gcn_cfg.conv_type)
        if conv_cls is None:
            raise ValueError(f"Unknown conv_type: {gcn_cfg.conv_type}. "
                             f"Choose from {list(self._CONV_REGISTRY)}")

        dims = (
            [gcn_cfg.in_channels]
            + [gcn_cfg.hidden_channels] * (gcn_cfg.num_layers - 1)
            + [gcn_cfg.out_channels]
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(gcn_cfg.num_layers):
            kwargs = {}
            if gcn_cfg.conv_type == "ChebConv":
                kwargs["K"] = 3  # Chebyshev polynomial order
            elif gcn_cfg.conv_type == "GATConv":
                kwargs["heads"] = 4
                kwargs["concat"] = (i < gcn_cfg.num_layers - 1)
                if kwargs["concat"]:
                    dims[i + 1] = dims[i + 1] * 4  # GAT expands dims

            self.convs.append(conv_cls(dims[i], dims[i + 1], **kwargs))
            self.norms.append(BatchNorm(dims[i + 1]))

        self.dropout = nn.Dropout(gcn_cfg.dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            if i < len(self.convs) - 1:          # no activation on last layer
                x = F.elu(x)
                x = self.dropout(x)
        return x   # [N, out_channels]

    def forward_data(self, data: Data) -> torch.Tensor:
        """Convenience wrapper accepting a PyG Data object directly."""
        return self.forward(data.x, data.edge_index)
