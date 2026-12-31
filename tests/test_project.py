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


def test_config_yaml_parameters_match_guide_defaults():
    """configs/*.yaml 的关键参数必须与 GUIDE 3.5-3.7 的登记值一致。"""
    from common.config import load_config

    train = load_config("train")
    ppo = train["ppo"]
    assert ppo["learning_rate"] == 0.001 and ppo["desired_kl"] == 0.01
    assert ppo["num_steps_per_env"] == 32 and ppo["max_iterations"] == 5000
    assert ppo["hidden_dims"] == [512, 512, 256] and ppo["activation"] == "elu"
    exp = train["experiments"]["five_finger"]
    assert exp["seed"] == 73118 and exp["resume"] is False and exp["save_interval"] == 25

    env = load_config("env")
    assert env["sim"]["timestep"] == 0.005 and env["sim"]["decimation"] == 10
    assert env["sim"]["impratio"] == 10
    assert env["action"]["delta_divisor"] == 24
    assert env["rewards"]["rotate"]["weight"] == 1.25
    assert env["rewards"]["rotate"]["drift_outside_factor"] == 0.1
    assert env["curriculum"]["weights"]["torque_penalty"] == [-0.1, -1.0]
    assert env["terminations"]["max_linear_speed"] == 1.0

    rnd = load_config("randomization")
    assert rnd["shared_contact_friction"] == [0.6, 1.4]
    assert rnd["cube_mass_scale"] == [0.7, 1.4]

    assert load_config("embodiment")["default_embodiment"] == "b2v4"
