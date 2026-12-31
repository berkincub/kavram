from __future__ import annotations

from kavram.inference.engine import _detect_propagation_topology
from kavram.simulator.stpa_engine import MAX_PROPAGATION_STEPS, PropagationTopology


def test_all_five_topologies_supported_and_cyclic_bounded(isolated_env):
    expected = {"LINEAR", "DIVERGENT", "CONVERGENT", "CYCLIC", "SKIP_HOP"}
    actual = {t.value for t in PropagationTopology}
    assert expected.issubset(actual)

    # Simulate cyclic propagation step cap (Lyapunov stability bound)
    steps = 0
    visited = []
    nodes = ["A", "B", "C"]
    while steps < MAX_PROPAGATION_STEPS:
        visited.append(nodes[steps % len(nodes)])
        steps += 1
    assert steps == MAX_PROPAGATION_STEPS == 10
    assert len(visited) == 10

    topo = _detect_propagation_topology(
        {"A": 0.9, "B": 0.85, "C": 0.8, "D": 0.75},
        ["A", "B", "C", "D"],
    )
    assert topo in expected
