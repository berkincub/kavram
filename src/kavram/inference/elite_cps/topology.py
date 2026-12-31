"""
elite_cps/topology.py — Dynamic Graph Attention Network (GAT)
=============================================================
Models the living topology of the facility. As VAV dampers close,
the attention weights drop below epsilon, dynamically severing
the topological edges in the adjacency matrix.
"""
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data

class DynamicFacilityGAT(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, heads: int = 4, dropout: float = 0.1):
        super(DynamicFacilityGAT, self).__init__()
        # GATv2 is more expressive for dynamic graphs than standard GAT
        self.conv1 = GATConv(in_channels, 64, heads=heads, dropout=dropout)
        self.conv2 = GATConv(64 * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.epsilon = 1e-4  # Threshold for physical disconnection (e.g., Damper 0% open)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        """
        Forward pass with dynamic edge dropping based on attention mechanisms.
        Simulates the fluid dynamics of building airflow.
        """
        # First Layer
        x, alpha1 = self.conv1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        x = F.dropout(x, p=0.1, training=self.training)
        
        # Second Layer
        x, alpha2 = self.conv2(x, edge_index, return_attention_weights=True)
        
        # Extract attention weights (shape: [num_edges, heads])
        # alpha2 is a tuple: (edge_index, attention_weights)
        curr_edge_index, att_weights = alpha2
        
        # Average attention across heads to get a singular physical connection strength
        mean_attention = att_weights.mean(dim=1)
        
        # DYNAMIC TOPOLOGY PRUNING
        # Drop edges where attention < epsilon (Simulating complete physical isolation)
        active_mask = mean_attention > self.epsilon
        dynamic_edge_index = curr_edge_index[:, active_mask]
        
        # The returned dynamic_edge_index reflects the ACTUAL physical state of the building
        return x, dynamic_edge_index
