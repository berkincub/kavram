from __future__ import annotations

import math
import uuid
import numpy as np
import pytest
import torch

from kavram.inference.level5_cps.anomaly import SparseMahalanobisShermanMorrison
from kavram.inference.level5_cps.ipc_shm import SharedMemoryArray
from kavram.inference.level5_cps.mjls_anomaly import RegimeAwareMJLS
from kavram.inference.level5_cps.pi_gnn import PhysicsInformedEdgeGNN
from kavram.inference.level5_cps.ukf_estimator import ReducedOrderUKF


def test_ukf_estimator_module_import_safe_and_steps():
    ukf = ReducedOrderUKF(full_dim=12, reduced_dim=4, dt=0.1)
    z = np.ones(12, dtype=np.float32) * 2.0
    out = ukf.step(z)
    assert out.shape == (12,)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_sparse_mahalanobis_distance_and_finite_output():
    det = SparseMahalanobisShermanMorrison(n_dims=4)
    rng = np.random.default_rng(7)
    for _ in range(20):
        d = det.update_and_distance(rng.normal(0.0, 0.1, size=4))
        assert math.isfinite(d)
    d_out = det.update_and_distance(np.array([10.0, -10.0, 10.0, -10.0]))
    assert math.isfinite(d_out) and d_out > 3.0


def test_regime_aware_mjls_viterbi_returns_valid_regime():
    mjls = RegimeAwareMJLS(n_regimes=5, hysteresis_penalty=2.0)
    r1 = mjls.step_viterbi(np.array([0.1, 0.1, 0.1]))
    r2 = mjls.step_viterbi(np.array([2.5, 2.5, 2.5]))
    assert 0 <= r1 < 5
    assert 0 <= r2 < 5


def test_pi_gnn_forward_float32_cpu():
    model = PhysicsInformedEdgeGNN(node_dim=6, actuator_dim=2, hidden_dim=8)
    H = torch.randn(4, 6, dtype=torch.float64)
    U = torch.randn(4, 2, dtype=torch.float64)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    out = model(H, U, edge_index)
    assert out.shape == (4, 8)
    assert out.dtype == torch.float32


def test_shared_memory_array_cleans_up_on_exception():
    shm_name = f"kavram_test_{uuid.uuid4().hex[:10]}"
    with pytest.raises(ValueError, match="boom"):
        with SharedMemoryArray(name=shm_name, shape=(4, 4), dtype=np.float64, create=True) as arr:
            assert arr.dtype == np.float32
            raise ValueError("boom")

    # Should be cleanly unlinked, so recreating with the same name succeeds
    with SharedMemoryArray(name=shm_name, shape=(4, 4), create=True) as arr2:
        arr2[:] = 1.0
        assert float(arr2.sum()) == 16.0
