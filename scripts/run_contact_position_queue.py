"""Bounded reward ablations followed by a gated continuation of the combined arm."""

import argparse
import fcntl
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from griprecover.training.guardian import ROOT, read_json, valid_checkpoint
from griprecover.training.runtime import write_json


def evaluation_summaries(directory, names):
    summaries = {}
    for name in names:
        report = read_json(directory / name / "reorient_gpu_ppo/evaluation.json", {})
        rows = [x for x in report.get("episodes", []) if x["controller"] == "ppo"]
        if (
            not report.get("complete")
            or not rows
            or not all(x["reset_valid"] for x in rows)
        ):
            raise RuntimeError(f"Incomplete pilot evaluation: {name}")
        if any(any(x["mujoco_warning_counts"]) for x in rows):
            raise RuntimeError(f"Numerical warning in pilot: {name}")
        summaries[name] = {
            "attempts": len(rows),
            "mean_error_deg": sum(x["final_orientation_error_rad"] for x in rows)
            / len(rows)
            * 180
            / 3.141592653589793,
            "successes": sum(x["is_success"] for x in rows),
            "mean_displacement_mm": sum(
                x["task_metrics"]["mean_displacement_m"] for x in rows
            )
            / len(rows)
            * 1000,
            "fraction_under_2_contacts": sum(
                x["task_metrics"]["fraction_under_2_contacts"] for x in rows
            )
            / len(rows),
            "mean_contact_fingers": sum(
                x["task_metrics"]["mean_contact_fingers"] for x in rows
            )
            / len(rows),
            "failed_fraction": sum(
                x["outcome"] not in ("success", "time_limit") for x in rows
            )
            / len(rows),
        }
    return summaries


def comparison(directory, names, limits):
    summaries = evaluation_summaries(directory, names)
    base, combined = summaries["baseline"], summaries["combined"]
    reasons = []
    if combined["mean_error_deg"] > max(
        limits["max_error_deg"], limits["error_ratio"] * base["mean_error_deg"]
    ):
        reasons.append("large_orientation_regression")
    if combined["failed_fraction"] > limits["max_failed_fraction"]:
        reasons.append("excessive_failures")
    if (
        combined["mean_displacement_mm"]
        > base["mean_displacement_mm"] + limits["max_extra_displacement_mm"]
    ):
        reasons.append("large_displacement_regression")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "summaries": summaries,
        "scope": "single-training-seed development gate; not a task-success claim",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=ROOT / "configs/training/reorient90_contact_position_queue.yaml",
    )
    args = parser.parse_args()
    plan = yaml.safe_load(args.plan.read_text())
    directory = ROOT / plan["output"]
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    saved = read_json(directory / "queue-plan.json")
    if saved is not None and saved != plan:
        raise ValueError("Queue plan changed")
    write_json(directory / "queue-plan.json", plan)
    status = read_json(
        directory / "queue-status.json", {"created_at": time.time(), "completed": []}
    )

    def publish(**fields):
        status.update(**fields, updated_at=time.time())
        write_json(directory / "queue-status.json", status)

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)

    def run_job(name, config):
        output = directory / name
        output.mkdir(exist_ok=True)
        previous = read_json(output / "status.json", {})
        if previous.get("state") == "completed":
            if name not in status["completed"]:
                status["completed"].append(name)
            return previous
        if (directory / "stop.request").exists():
            raise InterruptedError("queue stop requested")
        publish(state="running", current_job=name)
        monitor = None
        with (output / "supervisor.log").open("a") as stream:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "scripts/pod_guard.py",
                    "supervise",
                    "--gpu-config",
                    str(config),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                while child.poll() is None:
                    current = read_json(output / "status.json", {})
                    if (directory / "stop.request").exists() or time.time() - status[
                        "created_at"
                    ] > 86400:
                        (output / "stop.request").touch()
                    if monitor is None and current.get("active_process"):
                        monitor = subprocess.Popen(
                            [
                                str(ROOT / ".venv/bin/python"),
                                "scripts/watch_training_memory.py",
                                "--run-dir",
                                str(output),
                                "--repository",
                                str(ROOT),
                            ],
                            cwd=ROOT,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                        )
                    if monitor is not None and monitor.poll() not in (None, 0):
                        (output / "stop.request").touch()
                        raise RuntimeError("Memory monitor failed")
                    publish(
                        active_status=current,
                        memory=read_json(output / "memory-status.json", {}),
                    )
                    time.sleep(3)
                result = read_json(output / "status.json", {})
                if child.returncode or result.get("state") != "completed":
                    if result.get("state") == "stop_requested":
                        raise InterruptedError(f"Job {name} stopped by request")
                    raise RuntimeError(f"Job {name} stopped: {result.get('state')}")
                if name not in status["completed"]:
                    status["completed"].append(name)
                publish(active_status=result)
                return result
            finally:
                if child.poll() is None:
                    (output / "stop.request").touch()
                    child.wait(timeout=90)
                if monitor is not None and monitor.poll() is None:
                    monitor.terminate()
                    monitor.wait(timeout=15)

    try:
        for job in plan["pilots"]:
            run_job(job["name"], ROOT / job["config"])
        if plan.get("precision_selection"):
            from griprecover.training.precision_queue import continue_precision

            continue_precision(directory, plan, run_job, publish)
            return
        if not plan.get("main_config"):
            summary = {
                "scope": "Equal-budget single-training-seed development comparison; no automatic long continuation",
                "summaries": evaluation_summaries(
                    directory, [x["name"] for x in plan["pilots"]]
                ),
            }
            write_json(directory / "comparison.json", summary)
            publish(state="completed", current_job=None)
            return
        gate = comparison(directory, [x["name"] for x in plan["pilots"]], plan["gate"])
        write_json(directory / "pilot-comparison.json", gate)
        if not gate["passed"]:
            publish(state="review_required", current_job=None, gate=gate)
            return
        combined = read_json(directory / "combined/status.json")
        source = Path(combined["jobs"][0]["result"]["checkpoint"])
        if not valid_checkpoint(source):
            raise RuntimeError("Combined pilot checkpoint failed integrity check")
        cfg = yaml.safe_load((ROOT / plan["main_config"]).read_text())
        cfg["source_checkpoint"] = str(source)
        runtime_config = directory / "main-config.yaml"
        runtime_config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        run_job("main", runtime_config)
        publish(state="completed", current_job=None)
    except BaseException as error:
        publish(
            state="stopped"
            if isinstance(error, (InterruptedError, KeyboardInterrupt))
            else "failed",
            error=repr(error),
        )
        raise


if __name__ == "__main__":
    main()
