from __future__ import annotations

import math
import numpy as np

from kavram.inference.engine import (
    LAG_CONTEXT_STEPS,
    SEQ_LEN,
    NodeWindowBuffer,
    _build_lag_context_seq,
    _build_normalized_laplacian,
    _detect_propagation_topology,
    _heuristic_score,
    record_reflex_latency,
)


def test_build_normalized_laplacian_shape_and_symmetry():
    L = _build_normalized_laplacian(4, [(0, 1), (1, 2)])
    assert L.shape == (4, 4)
    assert np.allclose(L, L.T)
    assert np.all(np.isfinite(L))
    # Node 3 is isolated -> diagonal should be 1.0
    assert L[3, 3] == 1.0


def test_heuristic_score_nominal_vs_extreme():
    nominal = {
        "temperature": 22.0,
        "humidity": 45.0,
        "CO2": 450.0,
        "energy_consumption": 3.5,
        "vibration": 0.03,
        "pressure": 101.3,
        "air_quality_index": 70.0,
    }
    extreme = {
        "temperature": 65.0,
        "humidity": 95.0,
        "CO2": 3000.0,
        "energy_consumption": 15.0,
        "vibration": 0.9,
        "pressure": 115.0,
        "air_quality_index": 250.0,
    }
    s_nom = _heuristic_score(nominal)
    s_ext = _heuristic_score(extreme)
    assert 0.0 <= s_nom < 0.1
    assert 0.9 < s_ext <= 1.0


def test_heuristic_score_handles_nan_inf_inputs():
    score = _heuristic_score({"temperature": float("nan"), "CO2": float("inf")})
    assert math.isfinite(score)
    assert 0.0 <= score <= 1.0


def test_node_window_buffer_sliding_and_lag_seq():
    buf = NodeWindowBuffer()
    needed = SEQ_LEN + LAG_CONTEXT_STEPS
    for i in range(needed):
        assert buf.is_ready("N1") is False
        buf.push("N1", {"temperature": 22.0 + i * 0.1, "space_name": "R1", "floor": "L1"})

    assert buf.is_ready("N1") is True
    arr = buf.get_tensor("N1")
    assert arr.shape[0] == needed
    assert arr.dtype == np.float32

    short = np.ones((2, arr.shape[1]), dtype=np.float32)
    padded = _build_lag_context_seq(short, lag_steps=4)
    assert padded.shape == (4, arr.shape[1])


def test_detect_propagation_topology_single_and_multi(isolated_env):
    assert _detect_propagation_topology({"N1": 0.9}, ["N1"]) == "LINEAR"
    topo = _detect_propagation_topology(
        {"N1": 0.9, "N2": 0.85, "N3": 0.8, "N4": 0.75},
        ["N1", "N2", "N3", "N4"],
    )
    assert topo in {"LINEAR", "CONVERGENT", "DIVERGENT", "CYCLIC", "SKIP_HOP"}


def test_record_reflex_latency_stats(isolated_env):
    mn, avg, mx = record_reflex_latency(4.5, force_flush=False)
    assert mn <= avg <= mx
    assert avg >= 0.0
