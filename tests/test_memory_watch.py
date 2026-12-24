"""Memory bounds and a real Linux stop request without killing the trainer."""

import json
import platform
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/watch_training_memory.py"


def test_memory_thresholds_accept_normal_sampling_pool():
    module = runpy.run_path(str(SCRIPT))
    gib = module["GIB"]
    sample = {
        "rss_bytes": 40 * gib,
        "parent_rss_bytes": gib,
        "node_available_bytes": 100 * gib,
    }
    check = module["violations"]
    assert check(sample, 64 * gib, 4 * gib, 8 * gib) == []
    sample["parent_rss_bytes"] = 5 * gib
    assert check(sample, 64 * gib, 4 * gib, 8 * gib) == ["parent_rss_limit"]


@pytest.mark.skipif(platform.system() != "Linux", reason="Linux /proc monitor")
def test_monitor_requests_stop_after_two_real_measurements(tmp_path):
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=ROOT,
        start_new_session=True,
    )
    try:
        fields = Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()
        (tmp_path / "status.json").write_text(
            json.dumps(
                {
                    "state": "training",
                    "active_process": {"pid": child.pid, "start_ticks": fields[19]},
                }
            )
        )
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--run-dir",
                str(tmp_path),
                "--repository",
                str(ROOT),
                "--interval",
                "0.1",
                "--group-limit-gib",
                "0.000001",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "stop.request").exists()
        status = json.loads((tmp_path / "memory-status.json").read_text())
        assert status["state"] == "stop_requested_memory"
        assert status["consecutive_breaches"] == 2
        assert child.poll() is None  # Existing guardian owns termination.
    finally:
        child.kill()
        child.wait(timeout=3)
