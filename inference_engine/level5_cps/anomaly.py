"""
level5_cps/anomaly.py — Sparse Sherman-Morrison & EWC
=======================================================
Optimizes Mahalanobis distance calculation by enforcing 
Scipy Sparse matrices (CSR/DIA). Prevents the 5000x5000 
Covariance matrix from destroying the 8GB RAM limit.
"""
import torch
import numpy as np
import scipy.sparse as sp

class SparseMahalanobisShermanMorrison:
    def __init__(self, n_dims: int, decay: float = 0.999):
        self.n_dims = n_dims
        self.decay = np.float32(decay)
        
        # MEMORY OPTIMIZATION: Use Sparse Diagonal Matrix initially
        # 5000x5000 Dense float32 = 100MB. Sparse DIA = 40KB.
        self.inv_cov = sp.eye(n_dims, dtype=np.float32, format='csr')
        self.mean = np.zeros(n_dims, dtype=np.float32)

    def update_and_distance(self, x: np.ndarray) -> float:
        """
        Sparse Sherman-Morrison Rank-1 update.
        Maintains sparsity structure via thresholding to prevent dense explosion.
        """
        x = x.astype(np.float32)
        delta = x - self.mean
        
        # Sparse Matrix Vector Multiplication
        inv_cov_delta = self.inv_cov.dot(delta)
        
        # 1. Mahalanobis Distance
        distance_sq = np.dot(delta.T, inv_cov_delta)
        
        # 2. Update Mean
        self.mean = self.decay * self.mean + (1 - self.decay) * x
        
        # 3. Sparse Sherman-Morrison Update
        u = np.sqrt(1 - self.decay) * delta
        inv_cov_u = self.inv_cov.dot(u)
        denominator = np.float32(1.0) + np.dot(u.T, inv_cov_u)
        
        # MEMORY OPTIMIZATION: Do not use np.outer (which allocates a dense 5000x5000 matrix).
        # Use sparse matrix multiplication to generate the rank-1 update directly in sparse format.
        col_vec = sp.csr_matrix(inv_cov_u).T          # Shape: (N, 1)
        row_vec = sp.csr_matrix(self.inv_cov.T.dot(u))  # Shape: (1, N)
        
        sparse_update = col_vec.dot(row_vec)          # Shape: (N, N) sparse matrix
        
        # Thresholding directly on sparse data to keep it hyper-sparse
        # .data attribute holds the non-zero values
        sparse_update.data[np.abs(sparse_update.data) < 1e-5] = 0.0
        sparse_update.eliminate_zeros()
        
        self.inv_cov = (1 / self.decay) * (self.inv_cov - sparse_update / denominator)
        
        return float(np.sqrt(max(0.0, distance_sq)))

class ContinualLearningEWC:
    """Float32 optimized EWC with CPU offload."""
    def __init__(self, model: torch.nn.Module, lambda_ewc: float = 1000.0):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.fisher_information = {}
        self.opt_weights = {}

    def compute_fisher(self, dataloader, device: torch.device):
        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # Force Float32 CPU tensor
                self.fisher_information[name] = torch.zeros_like(param.data, device='cpu', dtype=torch.float32)
                self.opt_weights[name] = param.data.detach().cpu().clone().to(torch.float32)
