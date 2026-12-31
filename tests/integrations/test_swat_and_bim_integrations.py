from __future__ import annotations

from pathlib import Path

from kavram.integrations.swat_integration.schema import (
    SWAT_CHANNELS_51,
    SWAT_NOMINAL_BASELINES,
    SWAT_STAGES,
)
from kavram.integrations.swat_integration.topology import (
    EDGES,
    NODES,
    build_swat_topology,
)


def test_swat_schema_and_topology_consistent():
    assert len(SWAT_CHANNELS_51) == 51
    assert len(SWAT_STAGES) >= 6
    assert isinstance(SWAT_NOMINAL_BASELINES, dict)
    assert len(NODES) > 0 and len(EDGES) > 0
    g = build_swat_topology()
    assert g.number_of_nodes() == len(NODES)


def test_swat_sample_csv_present():
    sample = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "kavram"
        / "integrations"
        / "swat_integration"
        / "sample_data"
        / "synthetic_swat_sample.csv"
    )
    assert sample.exists()
    assert sample.stat().st_size > 100
