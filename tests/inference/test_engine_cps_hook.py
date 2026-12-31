from __future__ import annotations

from kavram.inference.engine import enrich_with_cps_context


def test_cps_hook_noop_when_disabled():
    readings = {"temperature": 22.0, "CO2": 450.0, "vibration": 0.03}
    out = enrich_with_cps_context(readings, enable_cps_safety=False, enable_regime_mjls=False)
    assert out == readings
    assert "lyapunov_energy" not in out
    assert "regime_id" not in out


def test_cps_hook_attaches_lyapunov_and_regime_when_enabled():
    readings = {"temperature": 45.0, "CO2": 1500.0, "vibration": 0.5}
    out = enrich_with_cps_context(readings, enable_cps_safety=True, enable_regime_mjls=True)
    assert "lyapunov_energy" in out
    assert "v_dot" in out
    assert "cps_action" in out
    assert isinstance(out["regime_id"], int)
    assert 0 <= out["regime_id"] < 5
