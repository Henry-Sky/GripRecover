"""Standalone Linux RSS monitor; deploy into outputs without changing live source."""

import argparse
import fcntl
import json
import os
import time
from collections import deque
from pathlib import Path

GIB = 1024**3


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(path, value):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def group_memory(identity, repository):
    if not identity:
        return None
    pid = identity["pid"]
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[19] != identity["start_ticks"]:
            return None
    except (FileNotFoundError, ProcessLookupError):
        return None
    rss = parent = count = 0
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
                or (entry / "cwd").resolve(strict=True) != repository
            ):
                raise RuntimeError("Unverified process group member")
            status = dict(
                line.split(":", 1)
                for line in (entry / "status").read_text().splitlines()
                if ":" in line
            )
            value = int(status.get("VmRSS", "0 kB").split()[0]) * 1024
            rss += value
            parent += value if int(entry.name) == pid else 0
            count += 1
        except (FileNotFoundError, ProcessLookupError):
            continue
    mem = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    return {
        "pid": pid,
        "process_count": count,
        "rss_bytes": rss,
        "parent_rss_bytes": parent,
        "node_available_bytes": int(mem["MemAvailable"].split()[0]) * 1024,
    }


def violations(sample, group_limit, parent_limit, minimum_available):
    return [
        name
        for name, exceeded in (
            ("group_rss_limit", sample["rss_bytes"] > group_limit),
            ("parent_rss_limit", sample["parent_rss_bytes"] > parent_limit),
            (
                "node_memory_pressure",
                sample["node_available_bytes"] < minimum_available,
            ),
        )
        if exceeded
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--group-limit-gib", type=float, default=64)
    parser.add_argument("--parent-limit-gib", type=float, default=4)
    parser.add_argument("--minimum-available-gib", type=float, default=8)
    parser.add_argument("--consecutive", type=int, default=2)
    args = parser.parse_args()
    if (
        min(
            args.interval, args.group_limit_gib, args.parent_limit_gib, args.consecutive
        )
        <= 0
    ):
        parser.error("Intervals, memory limits and confirmation count must be positive")
    directory = args.run_dir.resolve()
    repository = args.repository.resolve()
    lock = (directory / "memory-monitor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    history = deque(maxlen=31)
    breaches = 0
    previous = None
    while True:
        status = read_json(directory / "status.json")
        identity = status.get("active_process")
        if identity != previous:
            history.clear()
            breaches = 0
            previous = identity
        record = {
            "updated_at": time.time(),
            "monitor_pid": os.getpid(),
            "state": "monitoring",
        }
        if status.get("state") not in ("starting", "benchmarking", "training"):
            record.update(state="finished", training_state=status.get("state"))
            write_json(directory / "memory-status.json", record)
            return
        sample = group_memory(identity, repository)
        if sample:
            now = time.time()
            history.append((now, sample["rss_bytes"]))
            elapsed = now - history[0][0]
            growth = sample["rss_bytes"] - history[0][1]
            reasons = violations(
                sample,
                args.group_limit_gib * GIB,
                args.parent_limit_gib * GIB,
                args.minimum_available_gib * GIB,
            )
            breaches = breaches + 1 if reasons else 0
            record.update(
                **sample,
                violations=reasons,
                consecutive_breaches=breaches,
                growth_bytes=growth,
                growth_window_s=elapsed,
                trend_alert=elapsed >= 600 and growth > 2 * GIB,
                limits={
                    "group_gib": args.group_limit_gib,
                    "parent_gib": args.parent_limit_gib,
                    "minimum_available_gib": args.minimum_available_gib,
                },
            )
            if breaches >= args.consecutive:
                record["state"] = "stop_requested_memory"
                (directory / "stop.request").touch()
            # RSS sums include shared pages: use as a conservative process-group bound.
            log = directory / "memory-history.jsonl"
            if log.exists() and log.stat().st_size > 10 * 1024**2:
                log.replace(directory / "memory-history.previous.jsonl")
            with log.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        write_json(directory / "memory-status.json", record)
        if record["state"] == "stop_requested_memory":
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
