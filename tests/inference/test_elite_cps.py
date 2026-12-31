from __future__ import annotations

import math
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from kavram.inference.elite_cps import zmq_loop
from kavram.inference.elite_cps.anomaly import (
    ContinualLearningEWC,
    MahalanobisShermanMorrison,
)
from kavram.inference.elite_cps.safety import CyberPhysicalSafetyFilter
from kavram.inference.elite_cps.topology import DynamicFacilityGAT


def test_elite_zmq_loop_imports_without_pyzmq():
    zmq_loop.worker_init(3)
    res = zmq_loop.heavy_math_task([22.0, 0.02, 450.0])
    assert "mahalanobis" in res
    assert "safety_action" in res
    with pytest.raises(ImportError, match="pyzmq"):
        zmq_loop.ZeroMQOrchestrator()


def test_mahalanobis_sherman_morrison_detects_outlier_and_stabilizes():
    det = MahalanobisShermanMorrison(n_dims=3)
    rng = np.random.default_rng(42)
    for _ in range(30):
        d = det.update_and_distance(rng.normal(0.0, 0.1, size=3))
        assert math.isfinite(d)

    outlier_dist = det.update_and_distance(np.array([15.0, -12.0, 20.0]))
    assert math.isfinite(outlier_dist)
    assert outlier_dist > 5.0


def test_ewc_compute_fisher_and_loss_cpu():
    model = nn.Linear(4, 2)
    ewc = ContinualLearningEWC(model, lambda_ewc=100.0)
    x = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    ewc.compute_fisher(loader, torch.device("cpu"))

    loss_initial = ewc.ewc_loss(torch.device("cpu"))
    assert float(loss_initial.item()) == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)
    loss_shifted = ewc.ewc_loss(torch.device("cpu"))
    assert float(loss_shifted.item()) > 0.0


def test_safety_filter_kalman_and_lyapunov_shock():
    flt = CyberPhysicalSafetyFilter(state_dim=3)
    for _ in range(5):
        out = flt.step(np.array([0.1, 0.1, 0.1]))
    assert out["action"] in {"MONITOR", "NOMINAL", "AUTONOMOUS_MITIGATION", "HITL_REQUIRED"}

    shock = flt.step(np.array([50.0, 50.0, 50.0]))
    assert shock["v_dot"] > 1.0
    assert flt.last_lyapunov_energy > 1.0
    assert shock["action"] in {"AUTONOMOUS_MITIGATION", "HITL_REQUIRED"}


def test_dynamic_facility_gat_forward_shape_cpu():
    gat = DynamicFacilityGAT(in_channels=8, out_channels=4, heads=2, dropout=0.0)
    x = torch.randn(5, 8)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    out, attn = gat(x, edge_index)
    assert out.shape == (5, 4)
    assert attn is not None
