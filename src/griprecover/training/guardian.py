"""Project-local, bounded training queue; no cluster or system-service changes."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from griprecover.training.runtime import write_json

ROOT = Path(__file__).resolve().parents[3]


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def process_identity(pid):
    try:
        # /proc stat command names may contain spaces or parentheses.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "start_ticks": fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def same_process(identity):
    return identity is not None and process_identity(identity["pid"]) == identity


def terminate_group(identity, grace=20):
    def owned_members():
        if identity is None:
            return []
        pid = identity["pid"]
        current = process_identity(pid)
        if current is not None and current != identity:
            return []  # PID has been reused; never touch its new group.
        try:
            if current and os.getpgid(pid) != pid:
                raise RuntimeError("Refusing to stop a process without its own group")
        except ProcessLookupError:
            pass
        members = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) != pid or fields[0] == "Z":
                    continue
                if (
                    int(fields[3]) != pid
                    or int(fields[19]) < int(identity["start_ticks"])
                    or entry.stat().st_uid != os.getuid()
                    or (entry / "cwd").resolve(strict=True) != ROOT
                ):
                    raise RuntimeError("Refusing to stop an unverified group member")
                members.append(int(entry.name))
            except (FileNotFoundError, ProcessLookupError):
                continue
        return members

    def send(sig):
        if owned_members():
            try:
                os.killpg(identity["pid"], sig)
            except ProcessLookupError:
                pass

    send(signal.SIGTERM)
    deadline = time.monotonic() + grace
    while owned_members() and time.monotonic() < deadline:
        time.sleep(0.1)
    send(signal.SIGKILL)


def valid_checkpoint(path):
    try:
        manifest = read_json(Path(path) / "manifest.json")
        if not manifest or not isinstance(manifest.get("num_timesteps"), int):
            return False
        return all(
            hashlib.sha256((Path(path) / name).read_bytes()).hexdigest()
            == manifest["files"][name]
            for name in ("model.zip", "vecnormalize.pkl")
        )
    except (KeyError, FileNotFoundError):
        return False


def latest_checkpoint(directory):
    candidates = [
        p.parent
        for p in Path(directory).glob("attempt_*/checkpoints/step_*/manifest.json")
    ]
    valid = [p for p in candidates if valid_checkpoint(p)]
    return (
        max(valid, key=lambda p: read_json(p / "manifest.json")["num_timesteps"])
        if valid
        else None
    )


def choose_parallelism(results):
    complete = [r for r in results if r.get("complete")]
    if not complete:
        raise RuntimeError("No parallel benchmark completed")
    # Prefer fewer processes if throughput is within 5% of the fastest result.
    fastest = max(r["transitions_per_second"] for r in complete)
    return min(
        r["num_envs"] for r in complete if r["transitions_per_second"] >= fastest * 0.95
    )


def job_config(plan, task, method, count):
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    settings = plan["training"]
    cfg.update(
        task=task,
        task_config=plan.get("task_configs", {}).get(
            task, f"configs/tasks/{task}.yaml"
        ),
        seed=plan["training_seed"],
        total_timesteps=settings["total_timesteps"],
        num_envs=count,
        torch_threads=settings["torch_threads"],
        actor_initialization="grasp",
        checkpoint_every_timesteps=settings["checkpoint_every_timesteps"],
        start_method="forkserver",
        evaluation_seeds=plan["evaluation_seeds"],
        scope="Pod parallel single-seed learning experiment; no effectiveness claim",
    )
    cfg["ppo"].update(
        {
            k: settings[k]
            for k in ("n_steps", "batch_size", "n_epochs", "learning_rate", "target_kl")
        }
    )
    cfg["ppo"]["policy_kwargs"]["log_std_init"] = -2.120263536200091
    cfg["ppo"].update(plan.get("ppo_overrides", {}))
    if plan.get("warm_start_root"):
        cfg["warm_start"] = f"{plan['warm_start_root']}/{task}_{method}/attempt_1"
        cfg["allow_goal_range_transfer"] = plan.get("allow_goal_range_transfer", False)
        cfg["allow_reward_transfer"] = plan.get("allow_reward_transfer", False)
    if plan.get("development_evaluation"):
        cfg["development_evaluation"] = plan["development_evaluation"]
    if method == "wm_ppo":
        cfg["world_model"] = plan["world_model"]
    return cfg


class Guardian:
    def __init__(self, plan, directory):
        self.plan = plan
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        previous = read_json(self.directory / "status.json")
        if previous and previous["commit"] != commit:
            raise RuntimeError("Guardian source differs from existing run")
        self.status = previous or {
            "state": "starting",
            "commit": commit,
            "created_at": time.time(),
            "benchmarks": [],
            "jobs": [],
            "active_process": None,
        }
        saved = read_json(self.directory / "plan.json")
        if saved is not None and saved != plan:
            raise ValueError("Plan differs from existing run")
        write_json(self.directory / "plan.json", plan)

    def publish(self):
        self.status.update(updated_at=time.time(), guardian_pid=os.getpid())
        write_json(self.directory / "status.json", self.status)

    def stop_reason(self):
        if (self.directory / "stop.request").exists():
            return "stop_requested"
        if (
            time.time() - self.status["created_at"]
            > self.plan["limits"]["max_batch_wall_s"]
        ):
            return "batch_timeout"
        current = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).strip()
        if current != self.status["commit"] or dirty:
            return "source_changed"
        return None

    def execute(self, command, log, timeout, progress=None):
        environment = os.environ.copy()
        environment.update(
            {
                n: "1"
                for n in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            }
        )
        environment["PYTHONUNBUFFERED"] = "1"
        started = time.time()
        with Path(log).open("a") as stream:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            identity = process_identity(process.pid)
            self.status["active_process"] = identity
            self.publish()
            reason = None
            while process.poll() is None:
                reason = self.stop_reason()
                if not reason and time.time() - started > timeout:
                    reason = "job_timeout"
                heartbeat = read_json(progress) if progress else None
                if heartbeat:
                    self.status["training_progress"] = heartbeat
                    if (
                        time.time() - heartbeat["updated_at"]
                        > self.plan["limits"]["stale_progress_s"]
                    ):
                        reason = "stale_progress"
                elif (
                    progress
                    and time.time() - started > self.plan["limits"]["startup_grace_s"]
                ):
                    reason = "startup_timeout"
                self.publish()
                if reason:
                    terminate_group(identity, self.plan["limits"]["terminate_grace_s"])
                    break
                time.sleep(3)
            code = process.wait()
            # Also clean descendants when the trainer leader has already died.
            terminate_group(identity, self.plan["limits"]["terminate_grace_s"])
        self.status["active_process"] = None
        self.status["last_process"] = {
            "returncode": code,
            "reason": reason,
            "wall_s": time.time() - started,
        }
        self.publish()
        return code, reason

    def run(self):
        lock_path = ROOT / "outputs/.pod_training_guard.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Recover only the exact owned process identity; PID reuse cannot kill another job.
            orphan = self.status.get("active_process")
            terminate_group(orphan, self.plan["limits"]["terminate_grace_s"])
            self.status["active_process"] = None
            for job in self.status["jobs"]:
                for attempt in job["attempts"]:
                    if attempt["state"] == "running":
                        attempt.update(state="interrupted", reason="guardian_restarted")
            try:
                return self._run()
            finally:
                terminate_group(
                    self.status.get("active_process"),
                    self.plan["limits"]["terminate_grace_s"],
                )

    def _run(self):
        if self.stop_reason():
            self.status["state"] = self.stop_reason()
            self.publish()
            return
        self.status["state"] = "benchmarking"
        for count in self.plan["benchmark"]["candidates"]:
            if any(
                r.get("num_envs") == count and r.get("complete")
                for r in self.status["benchmarks"]
            ):
                continue
            previous_attempts = list(
                self.directory.glob(f"benchmark_{count}_attempt_*")
            )
            if len(previous_attempts) >= 2:
                self.status["benchmarks"].append(
                    {
                        "complete": False,
                        "num_envs": count,
                        "reason": "interrupted_attempt_limit",
                    }
                )
                continue
            target = (
                self.directory
                / f"benchmark_{count}_attempt_{len(previous_attempts) + 1}"
            )
            self.status["current_job"] = f"benchmark_{count}"
            command = [
                sys.executable,
                "scripts/benchmark_parallel.py",
                "--num-envs",
                str(count),
                "--steps",
                str(self.plan["benchmark"]["steps_per_env"]),
                "--warmup",
                str(self.plan["benchmark"]["warmup_steps"]),
                "--world-model",
                self.plan["world_model"],
                "--output",
                str(target),
            ]
            code, reason = self.execute(
                command,
                self.directory / f"benchmark_{count}.log",
                self.plan["benchmark"]["timeout_s"],
            )
            result = read_json(target / "result.json")
            if code or not result or not result.get("complete"):
                self.status["benchmarks"].append(
                    {
                        "complete": False,
                        "num_envs": count,
                        "returncode": code,
                        "reason": reason or "failed",
                    }
                )
                if reason in ("stop_requested", "batch_timeout", "source_changed"):
                    self.status["state"] = reason
                    self.publish()
                    return
                self.publish()
                continue
            self.status["benchmarks"].append(result)
            self.publish()
        count = choose_parallelism(self.status["benchmarks"])
        self.status.update(state="training", selected_num_envs=count)
        for task in self.plan["tasks"]:
            for method in self.plan["methods"]:
                name = f"{task}_{method}"
                existing = next(
                    (j for j in self.status["jobs"] if j["name"] == name), None
                )
                if existing and existing["state"] == "completed":
                    continue
                job = existing or {"name": name, "state": "pending", "attempts": []}
                if not existing:
                    self.status["jobs"].append(job)
                cfg = job_config(self.plan, task, method, count)
                job_dir = self.directory / name
                job_dir.mkdir(parents=True, exist_ok=True)
                config_path = job_dir / "config.yaml"
                config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                while len(job["attempts"]) <= self.plan["limits"]["max_retries"]:
                    if self.stop_reason():
                        self.status["state"] = self.stop_reason()
                        self.publish()
                        return
                    checkpoint = latest_checkpoint(job_dir)
                    attempt = job_dir / f"attempt_{len(job['attempts']) + 1}"
                    record = {
                        "output": str(attempt),
                        "resume_from": str(checkpoint) if checkpoint else None,
                        "state": "running",
                    }
                    job["attempts"].append(record)
                    job["state"] = "running"
                    self.status.update(current_job=name, training_progress=None)
                    command = [
                        sys.executable,
                        "scripts/run_pod_job.py",
                        "--config",
                        str(config_path),
                        "--output",
                        str(attempt),
                    ]
                    if checkpoint:
                        command += ["--resume", str(checkpoint)]
                    code, reason = self.execute(
                        command,
                        job_dir / f"attempt_{len(job['attempts'])}.log",
                        self.plan["limits"]["max_job_wall_s"],
                        attempt / "progress.json",
                    )
                    result = read_json(attempt / "result.json")
                    record.update(
                        returncode=code,
                        reason=reason,
                        state="completed"
                        if code == 0 and result and result.get("complete")
                        else "failed",
                    )
                    if record["state"] == "completed":
                        job.update(state="completed", result=result)
                        break
                    failure = read_json(attempt / "training.json", {})
                    worker_failures = list(attempt.glob("worker_*_reset_failure.json"))
                    if reason in ("stop_requested", "batch_timeout", "source_changed"):
                        self.status["state"] = reason
                        self.publish()
                        return
                    if worker_failures or failure.get("error_type") in (
                        "HoldResetError",
                        "FloatingPointError",
                        "ValueError",
                        "AssertionError",
                    ):
                        break
                if job["state"] != "completed":
                    job["state"] = "failed"
                    self.status.update(
                        state="failed",
                        error=f"{name} failed; automatic retries bounded",
                    )
                    self.publish()
                    return
                self.publish()
        self.status.update(state="completed", current_job=None)
        self.publish()
