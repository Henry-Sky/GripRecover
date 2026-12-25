"""Wait for completed 71M evaluation, audit development selection, prepare a bounded run."""

import argparse
import json
import math
import time
from pathlib import Path

import yaml

from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import file_digest, interface_contract
from griprecover.training.angle_continuation import (
    assert_angle_only_transfer,
    assess_candidate,
    choose_candidate,
)
from griprecover.training.guardian import ROOT, read_json, valid_checkpoint
from griprecover.training.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=ROOT / "configs/training/reorient90_angle_priority_plan.yaml",
    )
    parser.add_argument("--wait-seconds", type=float, default=7200)
    args = parser.parse_args()
    plan = yaml.safe_load(args.plan.read_text())
    output = ROOT / plan["output"]
    output.mkdir(parents=True, exist_ok=True)
    previous = ROOT / plan["previous_run"]
    start = time.time()
    status = {
        "state": "waiting_for_previous_evaluation",
        "created_at": start,
        "plan": plan,
    }
    while True:
        old = read_json(previous / "status.json", {})
        evaluation = read_json(previous / "reorient_gpu_ppo/evaluation.json", {})
        if (
            old.get("state") == "completed"
            and evaluation.get("complete")
            and evaluation.get("bundle_manifest", {}).get("num_timesteps", 0)
            >= plan["required_previous_timesteps"]
        ):
            break
        status.update(updated_at=time.time(), previous_state=old.get("state"))
        write_json(output / "preparation-status.json", status)
        if (
            old.get("state")
            in ("failed", "guardian_failed", "stop_requested", "source_changed")
            or time.time() - start >= args.wait_seconds
        ):
            raise RuntimeError(
                "Previous 71M training and evaluation are not complete; continuation not started"
            )
        time.sleep(10)
    write_json(output / "previous-final-evaluation.json", evaluation)
    status["previous_final_evaluation_sha256"] = file_digest(
        previous / "reorient_gpu_ppo/evaluation.json"
    )
    previous_rows = [x for x in evaluation["episodes"] if x["controller"] == "ppo"]
    valid_rows = [x for x in previous_rows if x.get("reset_valid")]
    status["previous_final_summary"] = {
        "attempts": len(previous_rows),
        "initialized": len(valid_rows),
        "successes": sum(x["is_success"] for x in previous_rows),
        "seeds": [x["seed"] for x in previous_rows],
        "mean_final_error_deg": sum(
            math.degrees(x["final_orientation_error_rad"]) for x in valid_rows
        )
        / len(valid_rows)
        if valid_rows
        else None,
        "warnings": sum(sum(x.get("mujoco_warning_counts", [])) for x in previous_rows),
    }
    candidates = []
    for name in plan["candidate_runs"]:
        for path in sorted(
            (ROOT / name / "reorient_gpu_ppo").glob("attempt_*/development-step_*.json")
        ):
            try:
                item = assess_candidate(
                    json.loads(path.read_text()),
                    plan["development_seeds"],
                    plan["position_tolerance_m"],
                )
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                candidates.append(
                    {
                        "eligible": False,
                        "reasons": [str(error)],
                        "evaluation": str(path),
                    }
                )
                continue
            item["evaluation"] = str(path)
            item["evaluation_sha256"] = file_digest(path)
            if item["eligible"] and not valid_checkpoint(Path(item["checkpoint"])):
                item["eligible"] = False
                item["reasons"].append("checkpoint_integrity_failure")
            candidates.append(item)
    write_json(output / "selection-candidates.json", candidates)
    selected = choose_candidate(candidates)
    cfg = yaml.safe_load((ROOT / plan["training_config"]).read_text())
    cfg["source_checkpoint"] = selected["checkpoint"]
    cfg["target_global_timesteps"] = selected["step"] + plan["additional_timesteps"]
    if plan["additional_timesteps"] % (cfg["num_envs"] * cfg["n_steps"]):
        raise ValueError("Additional budget must contain complete GPU rollouts")
    env = make_task(cfg)
    try:
        manifest = read_json(Path(selected["checkpoint"]) / "manifest.json")
        assert_angle_only_transfer(manifest["interface"], interface_contract(env))
        if env.config["hold"]["position_tolerance_m"] != plan["position_tolerance_m"]:
            raise ValueError(
                "Selection position tolerance differs from the actual task"
            )
    finally:
        env.close()
    runtime = output / "training-config.yaml"
    runtime.write_text(yaml.safe_dump(cfg, sort_keys=False))
    queue = {
        "schema_version": 1,
        "output": str(output / "training"),
        "pilots": [{"name": "angle_priority", "config": str(runtime)}],
    }
    (output / "queue-plan.yaml").write_text(yaml.safe_dump(queue, sort_keys=False))
    write_json(output / "selection.json", selected)
    status.update(
        state="prepared",
        updated_at=time.time(),
        selected=selected,
        additional_timesteps=plan["additional_timesteps"],
        target_global_timesteps=cfg["target_global_timesteps"],
        runtime_config=str(runtime),
    )
    write_json(output / "preparation-status.json", status)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
