"""Discover explicit project task registrations without importing GPU modules on Mac."""

from __future__ import annotations

import importlib
import pkgutil

import pod.tasks

TASK_PREFIX = "Mjlab-B2v4-"


def registration_modules() -> list[str]:
    """Only *_task modules register tasks; recipe factories have no side effects."""
    return sorted(
        module.name
        for module in pkgutil.walk_packages(pod.tasks.__path__, pod.tasks.__name__ + ".")
        if module.name.endswith("_task")
    )


def discover_tasks() -> list[str]:
    modules = registration_modules()
    for module in modules:
        importlib.import_module(module)
    try:
        from mjlab.tasks.registry import list_tasks
    except ModuleNotFoundError:
        # Mac 无 mjlab（注册模块自身为平台守卫空操作），无任务可列出
        return []
    return sorted(task for task in list_tasks() if task.startswith(TASK_PREFIX))
