"""P0 checks that run on Mac without importing Linux-only dependencies."""

from importlib import metadata, util
from pathlib import Path
import hashlib
import subprocess
import sys
import tomllib

from packaging.requirements import Requirement

from common.plant import fingerprint, load_run_env
from common.task_registry import discover_tasks

ROOT = Path(__file__).resolve().parents[1]


def test_editable_layout_and_project_metadata():
    assert metadata.version("griprecover") == "0.1.0"
    for name in ("common", "mac", "hands.b2v4.spec", "pod.runners"):
        assert util.find_spec(name) is not None


def test_cuda_dependencies_are_not_required_on_mac():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dependencies = [Requirement(item) for item in project["project"]["dependencies"]]
    gpu_names = {"mjlab", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib"}
    mac = {"sys_platform": "darwin", "platform_machine": "arm64"}
    linux = {"sys_platform": "linux", "platform_machine": "x86_64"}
    for dependency in dependencies:
        if dependency.name in gpu_names:
            assert dependency.marker is not None
            assert not dependency.marker.evaluate(mac)
            assert dependency.marker.evaluate(linux)


def test_original_model_assets_are_unchanged():
    expected = {
        "teleop.xml": "7f8838dd2472b38ddbe193c950000670829620bf3c95938d2a69d5fdc14791a2",
        "vision.xml": "9894aebde2ea1b3563cd2187f310773aba8ff5f175ed32882431601fa7661b08",
        "kinematics.urdf": "56e19e7cef0787ccdbed1e10b39e15dbe6449d6ad009cc3629200f33edd638a8",
    }
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT / "model/asset/b2v4" / name).read_bytes()).hexdigest() == digest


def test_discovery_returns_only_project_tasks():
    tasks = discover_tasks()
    assert tasks == sorted(tasks)
    assert all(task.startswith("Mjlab-B2v4-") for task in tasks)


def test_plant_fingerprint_is_order_independent_and_parameter_sensitive():
    assert fingerprint({"kp": 0.35, "dt": 0.005}) == fingerprint({"dt": 0.005, "kp": 0.35})
    assert fingerprint({"kp": 0.35}) != fingerprint({"kp": 0.36})


def test_recorded_config_loader_does_not_execute_python_tags(tmp_path):
    (tmp_path / "params").mkdir()
    (tmp_path / "params/env.yaml").write_text(
        "callback: !!python/name:os.system ''\nsequence: !!python/tuple [1, 2]\n"
    )
    loaded = load_run_env(tmp_path)
    assert loaded == {"callback": "name:os.system", "sequence": [1, 2]}


def test_hand_spec_import_keeps_mac_gpu_free():
    """hands.<name>.spec 必须可在 Mac 导入，且不得拖入 mjlab/torch。"""
    code = (
        "import sys, hands, hands.b2v4.spec;"
        "assert 'mjlab' not in sys.modules, 'spec 不得导入 mjlab';"
        "assert 'torch' not in sys.modules, 'spec 不得导入 torch'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
