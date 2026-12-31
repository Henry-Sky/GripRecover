"""Runtime checks and project-local caches for GPU entry points."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def configure_runtime() -> None:
    """Keep generated GPU caches in this project and require a Linux GPU runtime."""
    if sys.platform != "linux":
        raise RuntimeError(
            "mjlab entry points require Linux/CUDA. On Mac, run pytest or native MuJoCo checks."
        )
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("WARP_CACHE_PATH", str(PROJECT_ROOT / ".cache/warp"))
    os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache/torch"))
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; GPU training and play are not enabled.")


def run_entry(kind: str, module_name: str) -> None:
    """Load the heavy simulator only after platform-independent CLI help."""
    if len(sys.argv) == 1 or sys.argv[1:] in (["--help"], ["-h"]):
        parser = argparse.ArgumentParser(
            description=f"GripRecover {kind}; Linux/CUDA required for execution.",
            epilog=(
                "P1 registers runnable B2_v4 tasks in configs/*_task.py. "
                "Use a registered task followed by --help for its complete configuration."
            ),
        )
        if kind == "evaluation":
            parser.add_argument("--policy", help="PPO checkpoint path")
            parser.add_argument("--task", default="Mjlab-B2v4-Cube-Yaw")
            parser.add_argument("--envs", type=int, default=512)
            parser.add_argument("--seconds", type=float, default=60.0)
            parser.add_argument("--out", help="Output JSON path")
        else:
            parser.add_argument("task_id", help="Registered Mjlab-B2v4- task")
        parser.print_help()
        return
    configure_runtime()
    importlib.import_module(module_name).main()
