"""Develop cylinder grasp candidates, then validate frozen profiles on new seeds."""

import argparse
import copy
import json
from pathlib import Path

import yaml

from griprecover.envs.hold import DEFAULT_CONFIG, HoldEnv, HoldResetError
from griprecover.evaluation.hold import run_metadata
from griprecover.robots.wuji import ROOT

PROTOCOL = ROOT / "configs/evaluation/cylinder_grasp.yaml"


def task_for_profile(profile_path: Path, output_dir: Path) -> Path:
    task = yaml.safe_load(DEFAULT_CONFIG.read_text())
    task["grasp_profiles"]["cylinder"] = str(profile_path.resolve())
    path = output_dir / "task.yaml"
    path.write_text(yaml.safe_dump(task, sort_keys=False))
    return path


def measure(profile_path: Path, plan: dict, output_dir: Path, hold: bool) -> list[dict]:
    task_path = task_for_profile(profile_path, output_dir)
    rows = []
    for variation in plan["variations"]:
        env = HoldEnv(task_path, object_name="cylinder", variation=variation)
        for seed in range(
            plan["seeds"]["start"], plan["seeds"]["start"] + plan["seeds"]["count"]
        ):
            row = {"variation": variation, "seed": seed}
            try:
                _, info = env.reset(seed=seed)
            except HoldResetError as error:
                rows.append(
                    {
                        **row,
                        "reset_valid": False,
                        "is_success": False,
                        "reason": error.reason,
                        "details": error.details,
                    }
                )
                continue
            row.update(
                reset_valid=True,
                reset_parameters=info["reset_parameters"],
                contact_fingers=info["contact_fingers"],
            )
            if hold:
                max_position_error = 0.0
                while True:
                    _, _, terminated, truncated, info = env.step(env.reference_action)
                    max_position_error = max(
                        max_position_error, info["position_error_m"]
                    )
                    if terminated or truncated:
                        break
                row.update(
                    is_success=info["is_success"],
                    failed=info["failed"],
                    truncated=truncated,
                    max_position_error_m=max_position_error,
                    numerical_warning=info["numerical_warning"],
                )
            rows.append(row)
        env.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "validation"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol = yaml.safe_load(PROTOCOL.read_text())
    base = yaml.safe_load((ROOT / protocol["baseline_profile"]).read_text())
    output = args.output or ROOT / f"outputs/cylinder_grasp_{args.stage}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.parent / f"cylinder_{args.stage}"
    work.mkdir(exist_ok=True)
    report = {
        "complete": False,
        "stage": args.stage,
        "metadata": run_metadata(),
        "protocol": protocol,
        "profiles": [],
    }
    if args.stage == "development":
        entries = []
        for candidate in protocol["development"]["candidates"]:
            profile = copy.deepcopy(base)
            profile["initial_position_palm_m"][2] = candidate["initial_z_m"]
            flexion = candidate["finger_flexion_rad"]
            profile["position_rad"][4:] = [flexion, 0.0, flexion, flexion] * 4
            entries.append((candidate["name"], profile))
    else:
        entries = [
            (label, yaml.safe_load((ROOT / protocol[key]).read_text()))
            for label, key in (
                ("baseline", "baseline_profile"),
                ("candidate", "candidate_profile"),
            )
        ]
    for label, profile in entries:
        profile_path = work / f"{label}.yaml"
        profile_path.write_text(yaml.safe_dump(profile, sort_keys=False))
        rows = measure(
            profile_path, protocol[args.stage], work, args.stage == "validation"
        )
        result = {
            "name": label,
            "profile": profile,
            "attempted": len(rows),
            "initialized": sum(row["reset_valid"] for row in rows),
            "rows": rows,
        }
        if args.stage == "validation":
            result["successes"] = sum(row["is_success"] for row in rows)
        report["profiles"].append(result)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"{label}: initialized={result['initialized']}/{result['attempted']}"
            + (
                f", hold_successes={result['successes']}"
                if args.stage == "validation"
                else ""
            ),
            flush=True,
        )
    if args.stage == "development":
        # Prefer first candidate on ties: original and smaller changes are listed first.
        winner = max(report["profiles"], key=lambda row: row["initialized"])
        report["selected_candidate"] = winner["name"]
        report["selected_profile"] = winner["profile"]
        print(f"Development selection: {winner['name']}")
    report["complete"] = True
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
