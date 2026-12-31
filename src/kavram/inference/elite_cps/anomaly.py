"""
elite_cps/anomaly.py — Sherman-Morrison Mahalanobis & EWC
=========================================================
1. Calculates Mahalanobis Distance in O(N^2) instead of O(N^3)
   by using the Sherman-Morrison formula for streaming rank-1 updates.
   Applies periodic Cholesky decomposition to prevent floating-point drift.
2. Continual Learning (EWC) implementation with Fisher Information
   Matrix strictly constrained to CPU RAM.
"""
import torch
import numpy as np

class MahalanobisShermanMorrison:
    def __init__(self, n_dims: int, decay: float = 0.999):
        self.n_dims = n_dims
        self.decay = decay
        
        # Initialize Inverse Covariance Matrix (Precision Matrix) as Identity
        self.inv_cov = np.eye(n_dims, dtype=np.float64)
        self.mean = np.zeros(n_dims, dtype=np.float64)
        
        self.step_count = 0
        self.cholesky_reset_interval = 10000

    def update_and_distance(self, x: np.ndarray) -> float:
        """
        Processes a new streaming observation x in O(N^2) time.
        Updates mean and inverse covariance, returns Mahalanobis distance.
        """
        # Calculate deviation from current mean
        delta = x - self.mean
        
        # 1. Mahalanobis Distance Calculation (O(N^2))
        distance_sq = np.dot(delta.T, np.dot(self.inv_cov, delta))
        
        # 2. Update Mean
        self.mean = self.decay * self.mean + (1 - self.decay) * x
        
        # 3. Sherman-Morrison Rank-1 Update for Inverse Covariance (O(N^2))
        # (A + uv^T)^-1 = A^-1 - (A^-1 u v^T A^-1) / (1 + v^T A^-1 u)
        u = np.sqrt(1 - self.decay) * delta
        v = u  # Symmetric update
        
        inv_cov_u = np.dot(self.inv_cov, u)
        denominator = 1.0 + np.dot(v.T, inv_cov_u)
        
        # Rank-1 matrix to subtract
        numerator_matrix = np.outer(inv_cov_u, np.dot(self.inv_cov.T, v))
        self.inv_cov = (1 / self.decay) * (self.inv_cov - numerator_matrix / denominator)
        
        self.step_count += 1
        
        # 4. Prevent Floating-Point Drift (Cholesky Reset)
        if self.step_count % self.cholesky_reset_interval == 0:
            self._cholesky_stabilization()
            
        return float(np.sqrt(max(0.0, distance_sq)))

    def _cholesky_stabilization(self):
        """Re-computes exact inverse via Cholesky decomposition to fix float drift."""
        # Recover Covariance from Inverse Covariance
        cov = np.linalg.inv(self.inv_cov)
        # Symmetrize to fix minor numerical errors
        cov = (cov + cov.T) / 2.0
        # Add small ridge for numerical stability (Tikhonov regularization)
        cov += np.eye(self.n_dims) * 1e-6
        # Re-invert safely
        L = np.linalg.cholesky(cov)
        inv_L = np.linalg.inv(L)
        self.inv_cov = np.dot(inv_L.T, inv_L)


class ContinualLearningEWC:
    """
    Elastic Weight Consolidation (EWC)
    Prevents Catastrophic Forgetting during seasonal Concept Drifts.
    """
    def __init__(self, model: torch.nn.Module, lambda_ewc: float = 1000.0):
        self.model = model
        self.lambda_ewc = lambda_ewc
        # CRITICAL: Fisher and Opt_Weights live strictly in CPU RAM
        self.fisher_information = {}
        self.opt_weights = {}

    def compute_fisher(self, dataloader, device: torch.device):
        """Computes diagonal Fisher Information Matrix and offloads to CPU."""
        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.fisher_information[name] = torch.zeros_like(param.data, device='cpu')
                self.opt_weights[name] = param.data.detach().cpu().clone()

        # Dummy loss for fisher computation (e.g., NLL Loss)
        # Accumulate squared gradients
        for batch in dataloader:
            self.model.zero_grad()
            if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                x_b = batch[0].to(device)
                y_b = batch[1].to(device)
                output = self.model(x_b)
                if y_b.dtype in (torch.int64, torch.int32, torch.long) and output.ndim == 2 and output.shape[-1] > 1:
                    loss = torch.nn.functional.cross_entropy(output, y_b.long())
                else:
                    loss = torch.nn.functional.mse_loss(output, y_b.float())
            else:
                batch = batch.to(device)
                output = self.model(batch.x, batch.edge_index)
                loss = torch.nn.functional.mse_loss(output, batch.y)
            loss.backward()
            
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    # CPU offload immediately to prevent VRAM OOM
                    self.fisher_information[name] += (param.grad.detach().cpu() ** 2) / len(dataloader)

    def ewc_loss(self, device: torch.device) -> torch.Tensor:
        """Calculates EWC penalty, selectively transferring weights back to VRAM."""
        loss = torch.tensor(0.0, device=device)
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.fisher_information:
                # Transfer CPU Fisher weights to GPU only during the backward pass computation
                fisher_gpu = self.fisher_information[name].to(device)
                opt_gpu = self.opt_weights[name].to(device)
                
                loss += (fisher_gpu * (param - opt_gpu) ** 2).sum()
                
                # Cleanup manually if needed
                del fisher_gpu, opt_gpu
                
        return loss * (self.lambda_ewc / 2.0)
