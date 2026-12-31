from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_run_mas_cli_help_exits_zero():
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_mas.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "--web" in proc.stdout
    assert "--benchmark-mode" in proc.stdout


def test_defender_threads_importable_without_legacy_backend():
    import kavram.defender.backend.threads as threads

    assert hasattr(threads, "SensorMonitorThread")
    assert hasattr(threads, "MQTTBridgeThread")
