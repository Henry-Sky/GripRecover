"""Use the existing bounded process guardian for GPU training and CPU evaluation."""

import sys
from pathlib import Path

import yaml

from griprecover.policies.ppo import file_digest
from griprecover.training.guardian import ROOT, Guardian, latest_checkpoint, read_json


class GPUGuardian(Guardian):
    def __init__(self, config, directory):
        self.config = Path(config).resolve()
        self.cfg = yaml.safe_load(self.config.read_text())
        plan = {
            "gpu_config": self.cfg,
            "limits": {
                "max_retries": 1,
                "max_batch_wall_s": 86400,
                "max_job_wall_s": self.cfg["max_wall_s"],
                "stale_progress_s": 600,
                "startup_grace_s": 1800,
                "terminate_grace_s": 20,
            },
        }
        super().__init__(plan, directory)

    def _run(self):
        if self.cfg.get("required_completed_run"):
            previous = ROOT / self.cfg["required_completed_run"]
            status = read_json(previous / "status.json", {})
            evaluation = read_json(previous / "reorient_gpu_ppo/evaluation.json", {})
            if (
                status.get("state") != "completed"
                or not evaluation.get("complete")
                or evaluation.get("bundle_manifest", {}).get("num_timesteps", 0)
                < self.cfg.get("required_completed_timesteps", 50331648)
            ):
                raise ValueError(
                    "The required previous training and full evaluation must finish first"
                )
        validation = read_json(ROOT / self.cfg["validation_report"])
        if not validation or not validation.get("passed"):
            raise ValueError("GPU validation has not passed")
        if not validation.get("training_smoke", {}).get("passed") or not validation.get(
            "mac_replay", {}
        ).get("passed"):
            raise ValueError("GPU learning and portable Mac replay have not passed")
        for name, digest in validation["source_files"].items():
            if file_digest(ROOT / name) != digest:
                raise ValueError(f"GPU source changed after validation: {name}")
        if self.cfg["num_envs"] not in validation["validated_batch_sizes"]:
            raise ValueError("GPU batch size was not validated")
        if self.stop_reason():
            self.status["state"] = self.stop_reason()
            self.publish()
            return
        self.status.update(
            state="training",
            current_job="reorient_gpu_ppo",
            selected_num_envs=self.cfg["num_envs"],
        )
        if not self.status["jobs"]:
            self.status["jobs"].append(
                {"name": "reorient_gpu_ppo", "state": "pending", "attempts": []}
            )
        job = self.status["jobs"][0]
        job_dir = self.directory / "reorient_gpu_ppo"
        job_dir.mkdir(exist_ok=True)
        while len(job["attempts"]) <= self.plan["limits"]["max_retries"]:
            if self.stop_reason():
                self.status["state"] = self.stop_reason()
                self.publish()
                return
            source = latest_checkpoint(job_dir)
            attempt = job_dir / f"attempt_{len(job['attempts']) + 1}"
            record = {
                "output": str(attempt),
                "state": "running",
                "resume_from": str(source) if source else self.cfg["source_checkpoint"],
            }
            job["attempts"].append(record)
            job["state"] = "running"
            command = [
                sys.executable,
                "scripts/train_gpu_reorient.py",
                "--config",
                str(self.config),
                "--output",
                str(attempt),
            ]
            if source:
                command += ["--resume", str(source)]
            code, reason = self.execute(
                command,
                job_dir / f"attempt_{len(job['attempts'])}.log",
                self.cfg["max_wall_s"],
                attempt / "progress.json",
            )
            result = read_json(attempt / "result.json", {})
            reason = reason or self.stop_reason()
            record.update(
                returncode=code,
                reason=reason,
                state="completed" if not code and result.get("complete") else "failed",
            )
            if reason in ("stop_requested", "source_changed", "batch_timeout"):
                self.status["state"] = reason
                self.publish()
                return
            if record["state"] == "completed":
                if result["num_timesteps"] < self.cfg["target_global_timesteps"]:
                    raise RuntimeError(
                        "GPU training ended below requested global budget"
                    )
                job.update(state="evaluating", result=result)
                self.status.update(state="training", current_job="cpu_evaluation")
                evaluation_config = job_dir / "evaluation.yaml"
                evaluation_config.write_text(
                    yaml.safe_dump(
                        {
                            "schema_version": 1,
                            "controllers": ["fixed", "ppo"],
                            "seeds": self.cfg["final_evaluation_seeds"],
                            "deterministic": True,
                        }
                    )
                )
                output = job_dir / "evaluation.json"
                code, reason = self.execute(
                    [
                        str(ROOT / ".venv/bin/python"),
                        "scripts/evaluate_ppo.py",
                        "--checkpoint",
                        str(attempt),
                        "--config",
                        str(evaluation_config),
                        "--output",
                        str(output),
                    ],
                    job_dir / "evaluation.log",
                    1800,
                )
                evaluation = read_json(output, {})
                if reason in ("stop_requested", "source_changed", "batch_timeout"):
                    self.status["state"] = reason
                    self.publish()
                    return
                if code or not evaluation.get("complete"):
                    raise RuntimeError(f"Final CPU evaluation failed: {code} {reason}")
                job.update(state="completed", evaluation=evaluation["summary"])
                self.status.update(state="completed", current_job=None)
                self.publish()
                return
        job["state"] = "failed"
        self.status.update(state="failed", error="GPU attempts exhausted; inspect logs")
        self.publish()
