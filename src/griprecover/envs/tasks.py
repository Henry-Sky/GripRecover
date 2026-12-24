"""Construct each task from its own versioned configuration."""

from griprecover.envs.hold import HoldEnv
from griprecover.envs.incremental import IncrementalReorientEnv
from griprecover.envs.reorient import ReorientEnv
from griprecover.envs.rotate import RotateEnv
from griprecover.robots.wuji import ROOT


def make_task(config):
    name = config.get("task", "reorient")
    constructor = {"hold": HoldEnv, "reorient": ReorientEnv, "rotate": RotateEnv}[name]
    kwargs = {"variation": config["variation"]}
    if config.get("action_control"):
        if name != "reorient":
            raise ValueError("Incremental control currently supports Reorient only")
        return IncrementalReorientEnv(
            ROOT / config["task_config"],
            **kwargs,
            action_control=config["action_control"],
        )
    if name == "hold" and config.get("object"):
        kwargs["object_name"] = config["object"]
    return constructor(ROOT / config["task_config"], **kwargs)
