"""Construct each task from its own versioned configuration."""

from griprecover.envs.hold import HoldEnv
from griprecover.envs.reorient import ReorientEnv
from griprecover.envs.rotate import RotateEnv
from griprecover.robots.wuji import ROOT


def make_task(config):
    name = config.get("task", "reorient")
    constructor = {"hold": HoldEnv, "reorient": ReorientEnv, "rotate": RotateEnv}[name]
    kwargs = {"variation": config["variation"]}
    if name == "hold" and config.get("object"):
        kwargs["object_name"] = config["object"]
    return constructor(ROOT / config["task_config"], **kwargs)
