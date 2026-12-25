"""Select on canonical development episodes, then run a bounded continuation."""

import subprocess
from pathlib import Path

import yaml

from griprecover.training.guardian import ROOT, read_json, valid_checkpoint
from griprecover.training.precision import rank, safety_reasons, summarize
from griprecover.training.runtime import write_json


def candidates(directory, seeds, directions):
    reports = list(directory.glob("reorient_gpu_ppo/attempt_*/development-step_*.json"))
    reports += [directory / "reorient_gpu_ppo/evaluation.json"]
    result = []
    for path in reports:
        report = read_json(path)
        if report:
            item = summarize(report, seeds, directions)
            if not valid_checkpoint(Path(item["checkpoint"])):
                raise ValueError(f"Invalid development checkpoint: {path}")
            result.append(item)
    if not result:
        raise ValueError("No complete precision development evaluations")
    return result


def continue_precision(directory, plan, run_job, publish):
    settings = plan["precision_selection"]
    split = read_json(ROOT / settings["evaluation_split"])
    seeds = split["development_seeds"]
    directions = {
        str(x["seed"]): x["direction"] for x in split["development_direction_labels"]
    }
    baseline = summarize(
        read_json(ROOT / settings["baseline_evaluation"]), seeds, directions
    )
    results, eligible = {}, []
    for job in plan["pilots"]:
        items = candidates(directory / job["name"], seeds, directions)
        for item in items:
            item["branch"] = job["name"]
            item["safety_reasons"] = safety_reasons(item, baseline, settings["limits"])
        safe = [x for x in items if not x["safety_reasons"]]
        best = max(safe or items, key=rank)
        results[job["name"]] = {"best": best, "evaluated_checkpoints": items}
        if safe:
            eligible.extend(x for x in safe if x["successes"] > 0)
    selection = {
        "baseline": baseline,
        "branches": results,
        "scope": "Single-training-seed engineering selection on full 90deg starts",
        "eligible": bool(eligible),
    }
    if not eligible:
        selection["reason"] = "No safe branch achieved canonical development success"
        write_json(directory / "pilot-comparison.json", selection)
        publish(state="review_required", current_job=None, selection=selection)
        return
    best = max(eligible, key=rank)
    selection["selected"] = best
    write_json(directory / "pilot-comparison.json", selection)
    write_json(directory / "best-checkpoint.json", best)
    branch = next(x for x in plan["pilots"] if x["name"] == best["branch"])
    template = yaml.safe_load((ROOT / branch["config"]).read_text())
    batch = template["num_envs"] * template["n_steps"]
    total = ((settings["main_timesteps"] + batch - 1) // batch) * batch
    chunk = ((settings["phase_timesteps"] + batch - 1) // batch) * batch
    spent, phase = 0, 0
    while spent < total:
        phase += 1
        budget = min(chunk, total - spent)
        cfg = template.copy()
        cfg.update(
            source_checkpoint=best["checkpoint"],
            target_global_timesteps=best["steps"] + budget,
            seed=template["seed"] + phase,
        )
        if cfg.get("reset_mix", {}).get("near", 0):
            cfg["reset_mix"] = (
                {"full": 1.0, "near": 0.0, "stalled": 0.0}
                if spent + budget == total
                else {"full": 0.75, "near": 0.15, "stalled": 0.1}
                if phase >= 3
                else template["reset_mix"]
            )
        config = directory / f"main-phase-{phase}-config.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        name = f"main_phase_{phase}"
        status = run_job(name, config)
        result = status["jobs"][0]["result"]
        if result["num_timesteps"] != cfg["target_global_timesteps"]:
            raise RuntimeError(
                "Main phase did not reach its exact rollout-aligned budget"
            )
        # A restarted attempt reports its retry checkpoint as source_timesteps.
        # Count the whole phase budget, including progress before that retry.
        spent += budget
        items = candidates(directory / name, seeds, directions)
        safe = [x for x in items if not safety_reasons(x, baseline, settings["limits"])]
        best = max([best, *safe], key=rank)
        write_json(directory / "best-checkpoint.json", best)
        write_json(
            directory / "main-progress.json",
            {
                "completed_phases": phase,
                "additional_steps_spent": spent,
                "additional_steps_target": total,
                "best": best,
            },
        )
    final_config = directory / "final-evaluation.yaml"
    final_config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "controllers": ["fixed", "ppo"],
                "seeds": split["final_seeds"],
                "deterministic": True,
            }
        )
    )
    publish(state="final_evaluation", current_job="final_64")
    with (directory / "final-evaluation.log").open("a") as log:
        subprocess.run(
            [
                str(ROOT / ".venv/bin/python"),
                "scripts/evaluate_ppo.py",
                "--checkpoint",
                best["checkpoint"],
                "--config",
                str(final_config),
                "--output",
                str(directory / "final-evaluation.json"),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=3600,
            check=True,
        )
    report = read_json(directory / "final-evaluation.json", {})
    if not report.get("complete"):
        raise RuntimeError("Final held-out evaluation incomplete")
    publish(
        state="completed",
        current_job=None,
        selected=best,
        final_evaluation=report["summary"],
    )
